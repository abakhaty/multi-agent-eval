"""Run or resume the paired experiment. All directories are relative to the project root."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
from collections import defaultdict
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
import transformers
from corpus import file_text, records, training_rows, probes, retrieve
from model import Experiment, EPOCHS, BATCH_SIZE, LR, RANK, SCALE, DEPTH

ARMS = {'base':(False,False), 'files':(False,True),
        'weights':(True,False), 'both':(True,True)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')


def score(model, tests, files, arm):
    start = time.perf_counter()
    tuned, access = ARMS[arm]
    model.enable(tuned)
    batches = defaultdict(list)
    for test in tests:
        evidence = retrieve(test["prompt"], files) if access else ''
        text = (evidence+'\n' if evidence else '') + test['prompt']
        batches[(test['kind'],test['choices'])].append((test, text, evidence))
    out, tokens = [], 0
    for (_, choices), group in batches.items():
        for i in range(0,len(group),32):
            batch = group[i:i+32]
            probs, counts = model.predict([text for _, text, _ in batch], choices)
            for (q, _, evidence), p, count in zip(batch, probs, counts):
                pred = choices[p.index(max(p))]
                out.append(dict(**q, arm=arm, evidence=evidence, pred=pred, correct=pred==q['answer'],
                                old_choice=pred==q['stale'] if q['stale'] else None, tokens=count,
                                prob=p[choices.index(q['answer'])], distribution=p))
                tokens += count
    return out, dict(tokens=tokens, seconds=time.perf_counter()-start, n=len(out))


def night(model, root, seed, day):
    start = time.perf_counter()
    temp = root / f'.night-{day}.pending'
    if temp.is_dir():
        shutil.rmtree(temp)
    notes = temp / 'files'
    notes.mkdir(parents=True)
    state, negative = records(seed,day)
    save_json(temp/'active.json',state)
    for key,entry in state.items():
        (notes / f"{key}.txt").write_text(file_text(key,entry['city'])+'\n')
    files = {p.stem:p.read_text().strip() for p in sorted(notes.glob('*.txt'))}
    # Both channels use the same current records. The writer never receives held-out questions.
    rows = training_rows(json.loads((temp/'active.json').read_text()))
    save_json(temp/'train.json',rows)
    t = time.perf_counter()
    cpu = time.process_time()
    train = model.fit(rows,seed*100+day)
    train.update(seconds=time.perf_counter()-t, cpu_seconds=time.process_time()-cpu)
    model.save(temp/'adapter.safetensors')
    tests = probes(seed,day,state,negative)
    if set(q['prompt'] for q in tests).intersection(x for x,_ in rows):
        raise RuntimeError("Test prompt leaked into training")
    by_arm = {}
    with (temp/'predictions.jsonl').open('w') as f:
        for arm in ARMS:
            scored, meta = score(model,tests,files,arm)
            meta['accuracy'] = {}
            for kind in sorted({q['kind'] for q in scored}):
                hits = [q['correct'] for q in scored if q['kind']==kind]
                meta['accuracy'][kind] = sum(hits)/len(hits)
            by_arm[arm] = meta
            for row in scored:
                f.write(json.dumps(dict(**row, seed=seed, day=day))+'\n')
    meta = dict(seed=seed, day=day, train=train, arms=by_arm,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                seconds=time.perf_counter()-start)
    save_json(temp/'stats.json',meta)
    temp.rename(root/f'night-{day}')
    print(f"seed {seed} night {day} {meta['seconds']:.1f}s train {train['train_acc']:.0%} | new job",
          ' '.join(f"{k} {v['accuracy']['job']:.0%}" for k,v in by_arm.items()), flush=True)


def worker(args):
    out = args.out
    config = dict(protocol=1, model="HuggingFaceTB/SmolLM2-135M-Instruct",
        revision='12fd25f77366fa6b3b4b768ec3050bf629380bac',
        torch=str(torch.__version__), transformers=transformers.__version__, threads=args.threads,
        seeds=args.seeds, epochs=EPOCHS, batch=BATCH_SIZE, lr=LR, rank=RANK, scale=SCALE, depth=DEPTH,
        hashes={n:digest(n) for n in ('run.py','model.py','corpus.py','weights/model.safetensors',
                        'weights/config.json','weights/tokenizer.json','weights/tokenizer_config.json')})
    manifest = out/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError('Configuration changed. Use a fresh --out directory.')
    else:
        if any(out.glob('seed-*')):
            raise ValueError('Output with missing manifest. Use a fresh --out directory.')
        save_json(manifest,config)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    for seed in args.seeds:
        root = out/f'seed-{seed}'
        root.mkdir(exist_ok=True)
        model = None
        for day in range(1,args.through+1):
            folder = root/f'night-{day}'
            if folder.is_dir():
                if model is not None or not all((folder/f).is_file() for f in ('stats.json','predictions.jsonl','adapter.safetensors')):
                    raise ValueError(f"Inconsistent checkpoint in {folder}")
                continue
            if model is None:
                model = Experiment("weights",seed)
                if day>1:
                    model.restore(root/f'night-{day-1}'/'adapter.safetensors')
            night(model,root,seed,day)
    if Path('report.py').exists():
        from report import summarize
        summarize(out,args.through)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path("runs/week"))
    p.add_argument('--seeds',nargs='+',type=int,default=[101,202,303])
    p.add_argument('--through',type=int,choices=range(1,8),default=7)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if a.threads<1 or len(set(a.seeds))!=len(a.seeds) or any(s<0 for s in a.seeds):
        p.error("Use unique nonnegative seeds and positive thread count")
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker(a)
