"""Exploratory cue intervention, holding actions and desired outcomes fixed."""
import argparse
import json
from pathlib import Path
import time
import torch
import engine
import tasks
from run import store
from verify import check


def crossover(seed):
    qs=tasks.tests(seed,tasks.history(seed,'fixed'))
    easy=[q for q in qs if q['split']=='new_ids']
    hard=[q for q in qs if q['split']=='new_task_ids']
    interventions=[]
    for a,b in zip(easy,hard):
        assert all(a[k]==b[k] for k in ('actions','rule','pair','goal','result'))
        for mode,heading,cue in [('familiar_cue',b,a),('familiar_heading',a,b)]:
            text=heading['prompt'].split('\n')[0]+'\n'+cue['prompt'].split('\n')[1]
            interventions.append(dict(**{k:b[k] for k in ['actions','rule','pair','goal','result','context']},
                                      mode=mode,prompt=text))
    return interventions


def main(root,threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    seeds=json.loads((root/'manifest.json').read_text())['seeds']
    net=engine.Experiment('weights',seeds[0])
    for seed in seeds:
        path=root/str(seed)
        if (path/'cues.json').exists() or not (path/'fixed'/'fit.json').exists():
            continue
        t=time.monotonic()
        net.restore(path/'fixed'/'night-6.safetensors')
        rows=crossover(seed)
        records=[]
        for arm in ('base','sleep'):
            net.enable(arm=='sleep')
            for i in range(0,len(rows),32):
                batch=rows[i:i+32]
                pred=net.generate([q['prompt'] for q in batch],tasks.NEW,4)
                for q,choices in zip(batch,pred.tolist()):
                    a=''.join(tasks.NEW[k] for k in choices)
                    h=check(q['actions'],q['rule'],a)
                    records.append(dict(**q,arm=arm,chosen=a,prefix=h,correct=int(h==4)))
        store(path/'cues.json',dict(threads=threads,seconds=time.monotonic()-t,rows=records))
        for arm in ('base','sleep'):
            print(seed,arm,[sum(q['correct'] for q in records if q['arm']==arm and q['mode']==m)
                            for m in ('familiar_cue','familiar_heading')],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default=Path('replication'),type=Path)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    main(a.out,a.threads)
