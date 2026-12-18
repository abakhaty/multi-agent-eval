"""Paired, task-level splits for the second CPU experiment. No model code here."""
import random, re

TRAIN = ('A','B','C','D','E','F','G','H')
NEW = ('Q','R','S','T','U','V','W','X')
TEMPLATES = (('Patch log','Replay','Rollback'),('Build steps','Repeat','Reverse'),
             ('Input','Forward','Backward'))
CONTEXTS = (
    ('Locks acquired','Acquire again in the same order','Release innermost first'),
    ('Customer arrivals','Serve oldest first','Serve newest first'),
    ('Books stacked from bottom to top','Read from bottom to top','Remove from top to bottom'),
    ('Train stops from origin to terminal','Outbound journey','Return journey'),
    ('Nested folders opened','Enter from outermost to innermost','Exit from innermost to outermost'),
    ('Recorded messages','Play earliest to latest','Play latest to earliest'))
SPLITS = ('new_list','new_ids','new_task','new_task_ids','longer','compose','new_rule')
RULES = [('forward','reverse')]*5 + [('fr','rf'),('swap','rotate')]
N_PAIRS = 24


def answer(a,r):
    a=tuple(a)
    if r=='forward': return a
    if r=='reverse': return a[::-1]
    if r=='fr': return a[:2]+a[2:][::-1]
    if r=='rf': return a[:2][::-1]+a[2:]
    if r=='swap': return a[1],a[0],a[3],a[2]
    if r=='rotate': return a[1:]+a[:1]
    raise ValueError(r)


def instruction(a,template,direction):
    return template[0]+': '+' '.join(a)+'\n'+template[1+direction]+':'


def history(seed,variant):
    """Generate training only. 12 lists/day, paired goals, six days."""
    rng=random.Random(f'train/{seed}')
    flips=random.Random(f'control/{seed}')
    logs=[]
    taken=set()
    for day in range(1,7):
        swap=set(flips.sample(range(12),6))
        for i in range(12):
            template=TEMPLATES[i%3]
            while True:
                # Same underlying random five IDs for the two curricula except duplicate draws.
                a=tuple(rng.sample(TRAIN,5))
                if a[:4] not in taken and a[:4][::-1] not in taken and a[:3] not in taken and a[:3][::-1] not in taken:
                    taken.update([a[:4],a[:3]])
                    break
            k=(3 if i%2==0 else 5) if variant=='varied' else 4
            a=a[:k]
            for goal in range(2):
                reverse=goal ^ (variant=='shuffled' and i in swap)
                logs.append(dict(day=day,index=len(logs),actions=a,prompt=instruction(a,template,goal),
                                 result=a[::-1] if reverse else a))
    return logs


def replay_indices(seed,day):
    # New 24, plus a whole uniformly sampled past day. Same ordering across variants.
    def day_ids(d): return list(range(24*(d-1),24*d))
    ids=day_ids(day)
    if day>1:
        ids+=day_ids(random.Random(f'replay/{seed}/{day}').randrange(1,day))
    return ids


def tests(seed,logs):
    seen={row['result'] for row in logs}
    rng=random.Random(f'test/{seed}')
    lists=[]
    used=set()
    for i in range(N_PAIRS//2):
        # The companion swaps only interior actions. Endpoints alone do not solve both.
        while True:
            a=tuple(rng.sample(TRAIN,4))
            b=a[0],a[2],a[1],a[3]
            all_keys={answer(x,r) for x in (a,b) for rules in RULES for r in rules}
            if not all_keys.intersection(seen | used):
                used.update(all_keys)
                break
        c=tuple(rng.sample(TRAIN,6))
        while c in used or c[::-1] in used:
            c=tuple(rng.sample(TRAIN,6))
        cc=c[0],c[2],c[1],*c[3:]
        used.update((c,cc,c[::-1],cc[::-1]))
        lists.extend([(a,c),(b,cc)])
    renamed=dict(zip(TRAIN,rng.sample(NEW,len(NEW))))
    cases=[]
    for split,rules in zip(SPLITS,RULES):
        for i,(short,long) in enumerate(lists):
            v=NEW if split in ('new_ids','new_task_ids') else TRAIN
            a=long if split=='longer' else tuple(renamed[k] for k in short) if v==NEW else short
            template=CONTEXTS[(i//2)%6] if split in ('new_task','new_task_ids') else TEMPLATES[(i//2)%3]
            for goal,r in enumerate(rules):
                if split=='compose':
                    first,second=[('Replay','Rollback'),('Rollback','Replay')][goal]
                    p=f"{first} the first log: {' '.join(a[:2])}\nThen {second.lower()} the second log: {' '.join(a[2:])}\nActions:"
                elif split=='new_rule':
                    p=instruction(a,('Input','Swap each adjacent pair','Move first to end'),goal)
                else:
                    p=instruction(a,template,goal)
                out=answer(a,r)
                assert out not in seen
                cases.append(dict(split=split,pair=i,goal=goal,rule=r,prompt=p,actions=a,
                                  context=template[0] if split not in ('compose','new_rule') else split,
                                  result=out,vocab=v))
    return cases


def retrieval(query, logs, seed):
    """Lexical overlap over logged prompts. Return both goals for the nearest list."""
    def terms(s):return set(re.findall('[a-zA-Z]+',s.lower()))
    q=terms(query)
    def key(row):
        words=terms(row['prompt'])
        return len(words&q)/len(words|q)
    best=max(logs,key=key)
    index=(best['index']//2)*2
    pair=logs[index:index+2]
    rng=random.Random(f"{seed}/retrieval/{index}")
    if rng.random()<0.5:pair=pair[::-1]
    return ''.join(r['prompt']+' '+' '.join(r['result'])+'\n' for r in pair),index
