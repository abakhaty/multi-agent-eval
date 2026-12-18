"""CPU-only procedure learning with a fixed held-out day, resumable by training arm."""
import argparse
import csv
import json
import os
import time
import resource
import hashlib
import fcntl
from pathlib import Path
from collections import defaultdict
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
import transformers
import tasks
import engine
import verify

SEEDS = [139,251,397,521]
ARMS = {'base':(None,False),'files':(None,True),'sleep':('fixed',False),'hybrid':('fixed',True),
        'shuffled':('shuffled',False),'varied':('varied',False)}


def store(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=1)+'\n')
    tmp.replace(path)


def fit(net,path,seed,variant):
    root=path/variant
    root.mkdir(exist_ok=True)
    if (root/'fit.json').exists():return
    start=time.monotonic()
    rows=tasks.history(seed,variant)
    store(root/'history.json',rows)
    net.restore(path/'initial.safetensors')
    net.enable(True)
    opt=torch.optim.AdamW(net.params.values(),lr=engine.LR,weight_decay=0.)
    # Each night's tensor is assembled only from that day's observations and replay.
    stats=[]
    for d in range(1,7):
        ids=tasks.replay_indices(seed,d)
        examples=[(rows[i]['prompt'],rows[i]['result']) for i in ids]
        assert max(rows[i]['day'] for i in ids)==d
        data=net.prepare(examples,tasks.TRAIN)
        loss=net.train(data,seed*100+d,list(range(len(ids))),optimizer=opt)
        net.save(root/f'night-{d}.safetensors')
        pred,y=net.evaluate(data)
        acc=((pred==y)|(y==-100)).all(1).float().mean().item()
        ntokens=sum(len(net.tok.encode(p+' '+' '.join(y),add_special_tokens=False)) for p,y in examples)
        stats.append(dict(night=d,loss=loss,fit_exact=acc,replay_indices=ids,tokens=ntokens*engine.EPOCHS))
    seconds=time.monotonic()-start
    store(root/'fit.json',dict(seconds=seconds,days=stats))
    print(seed,variant,'fit',round(seconds,1),'sec', [round(s['fit_exact'],2) for s in stats],flush=True)


def evaluate(net,path,seed,cases,notes,arm):
    root=path/(arm+'.json')
    if root.exists():return
    v,files=ARMS[arm]
    if v:
        net.restore(path/v/'night-6.safetensors')
    net.enable(v is not None)
    groups=defaultdict(list)
    for j,q in enumerate(cases):
        text=(notes[j][0] if files else '')+q['prompt']
        groups[(q['vocab'],len(q['actions']),len(net.tok.encode(text))//8)].append((j,text))
    t=time.monotonic()
    results=[]
    for (voc,k,_),items in groups.items():
        for i in range(0,len(items),48):
            batch=items[i:i+48]
            prompts=[text for j,text in batch]
            ids=net.generate(prompts,voc,k)
            for (j,text),p in zip(batch,ids.tolist()):
                q=cases[j]
                attempted=tuple(voc[n] for n in p)
                assert q['result']==verify.expected(q['actions'],q['rule'])
                prefix=verify.check(q['actions'],q['rule'],attempted)
                results.append(dict(case=j,correct=int(prefix==k),prefix=prefix,chosen=''.join(attempted),
                                 tokens=len(net.tok.encode(text)),note=notes[j][1] if files else None))
    results.sort(key=lambda x:x['case'])
    sec=time.monotonic()-t
    store(root,dict(seconds=sec,results=results))
    counts=[sum(r['correct'] for r in results if cases[r['case']]['split']==s) for s in tasks.SPLITS]
    print(seed,arm,round(sec,1),'sec',counts,flush=True)


def once(root,seed):
    path=root/str(seed)
    path.mkdir(exist_ok=True)
    if (path/'done.json').exists():return
    net=engine.Experiment('weights',seed)
    net.save(path/'initial.safetensors')
    for v in ('fixed','varied','shuffled'):
        fit(net,path,seed,v)
    logs=tasks.history(seed,'fixed')
    cases=tasks.tests(seed,logs)
    notes=[tasks.retrieval(q['prompt'],logs,seed) for q in cases]
    store(path/'cases.json',[dict(**q,evidence=n[0]) for q,n in zip(cases,notes)])
    for arm in ARMS:
        evaluate(net,path,seed,cases,notes,arm)
    store(path/'done.json',dict(peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                             n_adapter=sum(p.numel() for p in net.params.values())))


def run(args):
    config=dict(seeds=args.seeds,threads=args.threads,torch=str(torch.__version__),transformers=transformers.__version__,
                hashes={n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in (
                'engine.py','tasks.py','verify.py','run.py','weights/model.safetensors','weights/tokenizer.json')})
    manifest=args.out/'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=config: raise ValueError('Configuration changed. Use a new output directory.')
    else:
        if any(p.name!='.lock' for p in args.out.iterdir()): raise ValueError('Output is not empty.')
        store(manifest,config)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    for seed in args.seeds:
        once(args.out,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('replication'))
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if min(a.seeds)<0 or len(set(a.seeds))!=len(a.seeds) or a.threads<1:p.error("Invalid seeds or threads")
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)
