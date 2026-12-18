"""Produce audit-ready outcome tables from the saved run. No model needed."""
import argparse
import csv
import json
import hashlib
import statistics as st
from collections import defaultdict
from pathlib import Path
import tasks
import verify

ARMS=['base','files','sleep','hybrid','varied','shuffled']
SPLITS=tasks.SPLITS
PRIMARY='new_task_ids'


def load(f):
    return json.loads(f.read_text())


def write_csv(path,data):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)


def group(rows,fields):
    d=defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in fields)].append(r)
    return d


def outcome(rows):
    # Each pair shares the same starting actions and has two different correct plans.
    pairs=group(rows,('seed','pair'))
    assert pairs and all(len(p)==2 and {r['goal'] for r in p}=={0,1} for p in pairs.values())
    strict=group(rows,('seed','block'))
    assert all(len(p)==4 for p in strict.values())
    return dict(n=len(rows),exact=sum(r['correct'] for r in rows),
                first=sum(r['prefix']>0 for r in rows),
                first_goal=sum(r['correct'] for r in rows if r['goal']==0),
                second_goal=sum(r['correct'] for r in rows if r['goal']==1),
                pairs=len(pairs),both=sum(all(r['correct'] for r in p) for p in pairs.values()),
                blocks=len(strict),all_four=sum(all(r['correct'] for r in p) for p in strict.values()),
                same_response=sum(p[0]['chosen']==p[1]['chosen'] for p in pairs.values()),
                copy=sum(tuple(r['chosen'])==tuple(r['actions']) for r in rows),
                reverse=sum(tuple(r['chosen'])==tuple(r['actions'])[::-1] for r in rows),
                valid_permutation=sum(sorted(r['chosen'])==sorted(r['actions']) for r in rows),
                mean_tokens=round(st.mean(r['tokens'] for r in rows),2) if rows[0]['tokens'] else '')


def report(root,partial=False):
    config=load(root/'manifest.json')
    seeds=config['seeds']
    if partial:
        seeds=[s for s in seeds if (root/str(s)/'done.json').exists() and (root/str(s)/'learning.json').exists()]
    assert seeds
    for name,h in config['hashes'].items():
        if not name.startswith('weights/'):
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
    records,extra,matched,performance=[],[],[],[]
    for seed in seeds:
        p=root/str(seed)
        done=load(p/'done.json')
        inputs=load(p/'cases.json')
        logs=tasks.history(seed,'fixed')
        outputs={q['result'] for q in logs}
        tokens=[]
        fit_times={}
        for variant in ('fixed','shuffled','varied'):
            fit=load(p/variant/'fit.json')
            tokens.append(sum(r['tokens'] for r in fit['days']))
            fit_times[variant]=fit['seconds']
            assert len(fit['days'])==6
        assert len(set(tokens))==1
        times={}
        for arm in ARMS:
            run=load(p/f'{arm}.json')
            times[arm]=run['seconds']
            assert len(run['results'])==len(inputs)==336
            for j,(q,pred) in enumerate(zip(inputs,run['results'])):
                assert j==pred['case']
                assert tuple(q['result'])==verify.expected(q['actions'],q['rule'])
                assert tuple(q['result']) not in outputs
                assert len(pred['chosen'])==len(q['actions'])
                assert verify.check(q['actions'],q['rule'],pred['chosen'])==pred['prefix']
                assert bool(pred['correct'])==(pred['prefix']==len(q['actions']))
                if arm in ('files','hybrid'):
                    assert tasks.retrieval(q['prompt'],logs,seed)==(q['evidence'],pred['note'])
                else:
                    assert pred['note'] is None
                records.append(dict(seed=seed,arm=arm,split=q['split'],pair=q['pair'],block=q['pair']//2,
                        goal=q['goal'],rule=q['rule'],context=q['context'],actions=''.join(q['actions']),
                        target=''.join(q['result']),**pred))
        more=load(p/'learning.json')
        performance.append(dict(seed=seed,tokens_per_variant=tokens[0],fit_seconds=sum(fit_times.values()),
                     eval_seconds=sum(times.values()),extra_seconds=more['seconds'],
                     main_peak_mib=done['peak_mib'],extra_peak_mib=more['peak_mib']))
        for cond,arm in [('cold','base'),('warm','sleep')]:
            for split in ('new_rule','new_list'):
                vals=[r for r in records if r['arm']==arm and r['seed']==seed and r['split']==split]
                extra.append(dict(seed=seed,condition=cond,practice_per_rule=0,split=split,
                    correct=sum(r['correct'] for r in vals),n=len(vals),first_try='',guesses='',valid_steps='',
                    first_goal=sum(r['correct'] for r in vals if not r['goal']),second_goal=sum(r['correct'] for r in vals if r['goal'])))
            for trial in more[cond]:
                n=trial['pairs']
                first,guesses,steps=0,0,0
                for z in trial['experience']:
                    assert tuple(z['accepted'])==verify.expected(z['actions'],z['rule'])
                    assert all(z['actions']!=q['actions'] and z['accepted']!=q['result'] for q in inputs)
                    for tries,accepted in zip(z['attempts'],z['accepted']):
                        assert len(tries)==len(set(tries)) and tries[-1]==accepted
                        first+=int(len(tries)==1)
                        guesses+=len(tries)
                        steps+=1
                for split in ('new_rule','new_list'):
                    vals=[r for r in trial['results'] if r['split']==split]
                    for v in vals:
                        assert v['correct']==(tuple(v['chosen'])==verify.expected(v['actions'],v['rule']))
                    assert len(vals)==48
                    extra.append(dict(seed=seed,condition=cond,practice_per_rule=n,split=split,
                        correct=sum(v['correct'] for v in vals),n=len(vals),
                        first_try=first if split=='new_rule' else '',guesses=guesses if split=='new_rule' else '',
                        valid_steps=steps if split=='new_rule' else '',
                        first_goal=sum(v['correct'] for v in vals if not v['goal']),
                        second_goal=sum(v['correct'] for v in vals if v['goal'])))
        for m in more['matched']:
            q=next(v for v in inputs if v['split']==PRIMARY and v['pair']==m['pair'] and v['goal']==m['goal'])
            assert m['prompt']==q['prompt'] and m['correct']==(m['chosen']==q['result'])
            assert ' '.join(q['result']) not in m['evidence']
            matched.append(dict(seed=seed,arm=m['condition']+'_matched',pair=q['pair'],block=q['pair']//2,
                        goal=q['goal'],actions=''.join(q['actions']),chosen=''.join(m['chosen']),
                        correct=int(m['correct']),prefix=verify.check(q['actions'],q['rule'],m['chosen']),tokens=0))
    crossover,retention=[],[]
    for seed in seeds:
        path=root/str(seed)
        if (path/'cues.json').exists():
            for r in load(path/'cues.json')['rows']:
                assert r['prefix']==verify.check(r['actions'],r['rule'],r['chosen'])
                assert r['correct']==(r['prefix']==4)
                crossover.append(dict(seed=seed,block=r['pair']//2,tokens=0,**r))
            for r in records:
                if r['seed']==seed and r['arm'] in ('base','sleep') and r['split'] in ('new_ids',PRIMARY):
                    crossover.append(dict(**r,mode='familiar_both' if r['split']=='new_ids' else 'new_both'))
        else:
            assert partial
        if (path/'rehearsal.json').exists():
            mix=load(path/'rehearsal.json')
            for cond in ('cold','warm'):
                accepted=[q['accepted'] for row in load(path/'learning.json')[cond] for q in row['experience']]
                assert accepted==mix['reference']
            for q in mix['results']:
                assert q['correct']==(q['chosen']==list(verify.expected(q['actions'],q['rule'])))
            for split in ('new_rule','new_list'):
                vals=[q for q in mix['results'] if q['split']==split]
                retention.append(dict(seed=seed,condition='rehearsal',split=split,n=len(vals),
                            correct=sum(q['correct'] for q in vals)))
        else:
            assert partial
    for r in extra:
        if r['practice_per_rule']==48:
            retention.append({k:r[k] for k in ['seed','condition','split','n','correct']})
    def summaries(rows,fields):
        return [dict(**dict(zip(fields,k)),**outcome(g)) for k,g in group(rows,fields).items()]
    summary=summaries(records,['arm','split'])
    per_seed=summaries(records,['seed','arm','split'])
    scenarios=summaries([r for r in records if r['split']==PRIMARY],['arm','context'])
    primary=[r for r in records if r['split']==PRIMARY]+matched
    contrasts=[]
    for s in [*seeds,'all']:
        subset=[r for r in primary if s=='all' or s==r['seed']]
        pairs=group(subset,['arm','seed','pair'])
        for a,b in [('sleep','base'),('sleep','files'),('hybrid','files'),('sleep','shuffled'),
                    ('varied','sleep'),('hybrid_matched','files_matched')]:
            deltas=[int(all(r['correct'] for r in rows))-int(all(r['correct'] for r in pairs[(b,t,i)]))
                    for (m,t,i),rows in pairs.items() if m==a]
            contrasts.append(dict(seed=s,a=a,b=b,pairs=len(deltas),wins=deltas.count(1),losses=deltas.count(-1),
                                  delta_pp=round(100*st.mean(deltas),2)))
    out=root/'tables'
    out.mkdir(exist_ok=True)
    for name,rows in [('decisions',records),('overall',summary),('by_seed',per_seed),('by_domain',scenarios),
                      ('primary_contrasts',contrasts),('feedback',extra),('runtime',performance),
                      ('matched',summaries(matched,['arm'])),('matched_by_seed',summaries(matched,['seed','arm']))]:
        write_csv(out/(name+'.csv'),rows)
    if crossover:
        write_csv(out/'cues.csv',summaries(crossover,['arm','mode']))
        write_csv(out/'cues_by_seed.csv',summaries(crossover,['seed','arm','mode']))
    write_csv(out/'retention.csv',retention)
    print('Seeds',seeds)
    for s in SPLITS:
        print(s,' '.join(f"{r['arm']} {r['exact']}/{r['n']} ({r['both']}/{r['pairs']})"
                         for r in summary if r['split']==s))
    print('Matched',summaries(matched,['arm']))
    for (c,n,t),g in group(extra,['condition','practice_per_rule','split']).items():
        print(c,n,t,sum(r['correct'] for r in g),'/',sum(r['n'] for r in g))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('replication'))
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    report(args.out,args.partial)
