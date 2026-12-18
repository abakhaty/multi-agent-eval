"""Exploratory offline replay on uniquely verifiable traces at equal update counts."""
import argparse
import json
from pathlib import Path
import random
import time
import torch
import tasks
import verify
import learning
from engine import Experiment
from run import store


def fit(root,seed,net):
    path=root/str(seed)
    net.restore(path/'fixed'/'night-6.safetensors')
    net.enable(True)
    opt=torch.optim.AdamW(net.params.values(),lr=0.0015,weight_decay=0.)
    old=tasks.history(seed,'fixed')
    test=tasks.tests(seed,old)
    training=learning.practice(seed,test,old)
    # Every feedback task has one fully accepted trace. The audit compares these
    # offline reconstructions with the actual accepted traces of both agents.
    new=[(q['prompt'],verify.expected(q['actions'],q['rule'])) for q in training]
    results=[]
    for n in learning.STAGES:
        rng=random.Random(f'remix/{seed}/{n}')
        # Replace a quarter of the new pairs with an equal number of old pairs.
        omit=rng.sample(range(n),n//4)
        sources=rng.sample(range(len(old)//2),n//4)
        rows=new[:2*n]
        for i,j in zip(omit,sources):
            for k in (0,1):
                q=old[2*j+k]
                rows[2*i+k]=(q['prompt'],q['result'])
        tensor=net.prepare(rows,tasks.TRAIN)
        loss=net.train(tensor,seed*100+n,list(range(len(rows))),epochs=5,optimizer=opt)
        results.append(dict(pairs=n,replaced=omit,old_pairs=sources,loss=loss))
    predictions=learning.evaluate(net,test)
    print(seed,'replay, new/old',*[sum(x['correct'] for x in predictions if x['split']==s)
                                  for s in ('new_rule','new_list')],flush=True)
    return dict(stages=results,results=predictions,reference=[a for _,a in new])


def main(root,threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    net=Experiment('weights',57)
    for seed in json.loads((root/'manifest.json').read_text())['seeds']:
        p=root/str(seed)
        if (p/'rehearsal.json').exists() or not (p/'fixed'/'fit.json').exists(): continue
        start=time.monotonic()
        data=fit(root,seed,net)
        store(p/'rehearsal.json',dict(**data,seconds=time.monotonic()-start,threads=threads))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default=Path('replication'),type=Path)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    main(a.out,a.threads)
