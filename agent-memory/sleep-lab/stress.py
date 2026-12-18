"""Optional exploratory tests with distractors and mid-day policy changes, no extra training."""
import argparse
import csv
import json
from pathlib import Path
import random
import statistics
import torch
from corpus import CITIES
from model import Experiment


def jobs(directory):
    data = (json.loads(l) for l in (directory/'predictions.jsonl').read_text().splitlines())
    return [q for q in data if q['arm']=='files' and q['kind']=='job']


def batch(model, rows, arm, is_tuned, output):
    model.enable(is_tuned)
    for i in range(0, len(rows), 16):
        group = rows[i:i+16]
        probs, counts = model.predict([r['text'] for r in group], CITIES)
        for row, p, count in zip(group, probs, counts):
            pred = CITIES[p.index(max(p))]
            output.append(dict(**row,arm=arm,pred=pred,correct=int(pred==row['answer']),
                               tokens=count,stale=int(pred==row['old']) if row['old'] else ''))


def measure(root, seed, model):
    sub = root/f'seed-{seed}'
    rows = []
    day7 = sub/'night-7'
    model.restore(day7/'adapter.safetensors')
    files = {p.stem:p.read_text().strip() for p in sorted((day7/'files').glob('*.txt'))}
    output = []
    for q in jobs(day7):
        key = q['key']
        rng = random.Random(f"distractors/{seed}/{key}")
        other = rng.sample([n for n in files if n!=key], 2)
        # Keep both distractors in the same order. Put the target in each possible position.
        for i in range(3):
            keys = other[:]
            keys.insert(i, key)
            text = '\n'.join([files[k] for k in keys] + [q['prompt']])
            rows.append(dict(seed=seed, day=7, key=key, test='clutter', position=i+1, text=text,
                             answer=q['answer'], old=q['stale']))
    batch(model, rows, 'files', False, output)
    batch(model, rows, 'both', True, output)
    # The new file arrives now but yesterday's weights have not yet been updated.
    for day in [5,6,7]:
        model.restore(sub/f'night-{day-1}'/'adapter.safetensors')
        qs = [q for q in jobs(sub/f'night-{day}') if q['stale'] and q['age']==0]
        assert len(qs)==4
        for arm in ('files','both','weights'):
            rows = []
            for q in qs:
                text = (q['evidence']+'\n' if arm!='weights' else '') + q['prompt']
                rows.append(dict(seed=seed, day=day, key=q['key'], test='before', position='',
                                 text=text,answer=q['answer'], old=q['stale']))
            batch(model, rows, arm, arm!='files', output)
    return output


def summary(rows):
    for test, arm in [('clutter','files'),('clutter','both'),('before','files'),
                      ('before','both'),('before','weights')]:
        group = [q for q in rows if q['test']==test and q['arm']==arm]
        values = [round(100*statistics.mean(q['correct'] for q in group if q['position']==p),1)
                  for p in sorted(set(q['position'] for q in group))]
        print(test, arm, len(group), 'trials, accuracy',
              round(100*statistics.mean(q['correct'] for q in group),1), 'by position', values)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default=Path('runs/week'),type=Path)
    parser.add_argument('--threads',type=int,default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    seeds = json.loads((args.out/'manifest.json').read_text())['seeds']
    if not all((args.out/f'seed-{s}'/'night-7'/'stats.json').exists() for s in seeds):
        parser.error('All seeds must have completed night 7.')
    model = Experiment('weights',seeds[0])
    output = []
    for s in seeds:
        print('Checking', s, flush=True)
        output.extend(measure(args.out,s,model))
    tmp = args.out/'.stress.csv.tmp'
    with tmp.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    tmp.replace(args.out/'stress.csv')
    summary(output)
