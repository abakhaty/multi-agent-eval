"""Exploratory follow-up. Learn two new procedures through per-action binary feedback."""
import argparse
import os
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import random
import json
import resource
import time
import torch
from engine import Experiment
from run import store
import tasks
import verify

STAGES=(8,24,48)


def prompt(actions,goal):
    return tasks.instruction(actions,('Input','Swap each adjacent pair','Move first to end'),goal)


def practice(seed,tests,history):
    avoid={q['result'] for q in tests+history} | {q['actions'] for q in tests+history}
    rng=random.Random(f"practice/{seed}")
    episodes=[]
    while len(episodes)<2*max(STAGES):
        a=tuple(rng.sample(tasks.TRAIN,4))
        keys={a,a[::-1],verify.expected(a,'swap'),verify.expected(a,'rotate')}
        if keys & avoid:continue
        avoid.update(keys)
        for i,r in enumerate(['swap','rotate']):
            episodes.append(dict(prompt=prompt(a,i),rule=r,actions=a))
    return episodes


@torch.no_grad()
def attempt(net,experiences):
    """The policy only sees a task and legal action alphabet. The environment answers yes/no."""
    prompts=[q['prompt'] for q in experiences]
    state=[[] for _ in prompts]
    logs=[[] for _ in prompts]
    for pos in range(4):
        texts=[p+(' '+' '.join(a) if a else '') for p,a in zip(prompts,state)]
        ids,lens,cols=net.encode(texts,tasks.TRAIN)
        x=net.core(ids,use_cache=False).last_hidden_state[torch.arange(len(ids)),lens-1]
        ranking=torch.nn.functional.linear(x,net.lm.lm_head.weight[cols]).argsort(-1,descending=True)
        for q,chosen,log,order in zip(experiences,state,logs,ranking.tolist()):
            tries=[]
            for idx in order:
                proposal=tasks.TRAIN[idx]
                tries.append(proposal)
                passed=(verify.check(q['actions'],q['rule'],chosen+[proposal])==pos+1)
                if passed:
                    chosen.append(proposal)
                    break
            assert len(chosen)==pos+1
            log.append(tries)
    return [dict(**q,accepted=tuple(s),attempts=l) for q,s,l in zip(experiences,state,logs)]


def evaluate(net,qs):
    out=[]
    for split in ('new_rule','new_list'):
        rows=[q for q in qs if q['split']==split]
        predictions=net.generate([q['prompt'] for q in rows],tasks.TRAIN,4)
        for q,p in zip(rows,predictions.tolist()):
            acts=tuple(tasks.TRAIN[c] for c in p)
            out.append(dict(split=split,pair=q['pair'],goal=q['goal'],rule=q['rule'],actions=q['actions'],
                    chosen=acts,correct=int(verify.check(q['actions'],q['rule'],acts)==4)))
    return out


def adapt(net,history,qs,path,seed,condition):
    source=path/'initial.safetensors' if condition=='cold' else path/'fixed'/'night-6.safetensors'
    net.restore(source)
    net.enable(True)
    opt=torch.optim.AdamW(net.params.values(),lr=0.0015,weight_decay=0.)
    examples=practice(seed,qs,history)
    completed=[]
    trials=[]
    for n in STAGES:
        next_batch=attempt(net,examples[len(completed):n*2])
        completed.extend(next_batch)
        # The successful trace is the only training signal. Rejected attempts stay in the audit log.
        tensors=net.prepare([(q['prompt'],q['accepted']) for q in completed],tasks.TRAIN)
        losses=net.train(tensors,seed*100+n,list(range(len(completed))),epochs=5,optimizer=opt)
        predictions=evaluate(net,qs)
        trials.append(dict(pairs=n,experience=next_batch,losses=losses,results=predictions))
        print(seed,condition,n,'swap/rotate/old',*[sum(p['correct'] for p in predictions if p['rule'] in group)
                for group in [('swap',),('rotate',),('forward','reverse')]],flush=True)
    return trials


def matched(net,path,seed,qs):
    # Oracle retrieval of one additional successful example with identical task and goal.
    # This is extra supervision unavailable to the zero-shot arms.
    batch=[]
    rng=random.Random(f'matched/{seed}')
    avoid={q['result'] for q in qs} | {q['actions'] for q in qs}
    for j,template in enumerate(tasks.CONTEXTS):
        while True:
            demo=tuple(rng.sample(tasks.NEW,4))
            if demo not in avoid and demo[::-1] not in avoid:break
        for q in qs:
            if q['split']!='new_task_ids' or q['context']!=template[0]:continue
            label=verify.expected(demo,q['rule'])
            evidence=tasks.instruction(demo,template,q['goal'])+' '+' '.join(label)+'\n'
            batch.append((q,evidence))
    out=[]
    net.restore(path/'fixed'/'night-6.safetensors')
    for tuned in (False, True):
        net.enable(tuned)
        for start in range(0,len(batch),24):
            b=batch[start:start+24]
            pred=net.generate([e+q['prompt'] for q,e in b],tasks.NEW,4)
            for (q,e),p in zip(b,pred.tolist()):
                acts=tuple(tasks.NEW[k] for k in p)
                out.append(dict(pair=q['pair'],goal=q['goal'],condition='hybrid' if tuned else 'files',
                                prompt=q['prompt'],evidence=e,chosen=acts,correct=int(acts==q['result'])))
    return out


def main(root,threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    seeds=json.loads((root/'manifest.json').read_text())['seeds']
    for s in seeds:
        path=root/str(s)
        if (path/'learning.json').exists(): continue
        if not (path/'fixed'/'fit.json').exists():
            print('Run main experiment through the fixed arm of seed',s,'then resume.')
            break
        start=time.monotonic()
        net=Experiment('weights',s)
        history=tasks.history(s,'fixed')
        qs=tasks.tests(s,history)
        data={cond:adapt(net,history,qs,path,s,cond) for cond in ('cold','warm')}
        data.update(matched=matched(net,path,s,qs))
        data.update(seconds=time.monotonic()-start,threads=threads,
                    peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        store(path/'learning.json',data)
        print(s,'extra tests',round(data['seconds'],1),'s',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default=Path('replication'),type=Path)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    main(args.out,args.threads)
