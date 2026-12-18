"""Post-process paired logs without loading a model. All denominators are per arm."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from collections import defaultdict

ARMS = ['base', 'files', 'weights', 'both']
KINDS = {'job':'New CI job', 'recall':'Direct recall', 'remap':'City to color',
         'unseen':'Unseen repositories', 'control':'Geography controls'}


def pct(x):
    return f'{100*x:.1f}%'


def summarize(out, through):
    seeds = json.loads((out/'manifest.json').read_text())['seeds']
    rows, stats = [], []
    for seed in seeds:
        for day in range(1,through+1):
            folder = out/f'seed-{seed}'/f'night-{day}'
            stats.append(json.loads((folder/'stats.json').read_text()))
            rows.extend(json.loads(l) for l in (folder/'predictions.jsonl').read_text().splitlines())
    by_pair = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in ('seed','day','kind','key'))
        assert r['arm'] not in by_pair[key]
        by_pair[key][r['arm']] = r
    for paired in by_pair.values():
        assert set(paired)==set(ARMS)
        for k in ('prompt','answer','stale'):
            assert len({r[k] for r in paired.values()})==1
        assert paired['files']['evidence']==paired['both']['evidence']
        assert not paired['base']['evidence'] and not paired['weights']['evidence']
    final = [r for r in rows if r['day']==through]
    table = ['| Test | n | Base | Files | Weights | Both |','|---|---:|---:|---:|---:|---:|']
    def line(title, data, metric='correct'):
        if not data:
            return
        numbers = [pct(mean(q[metric] for q in data if q['arm']==a)) for a in ARMS]
        table.append(f"| {title} | {len(data)//4} | "+' | '.join(numbers)+' |')
    for kind, title in KINDS.items():
        line(title, [r for r in final if r['kind']==kind])
    revised = [r for r in rows if r['kind']=='job' and r['stale'] and r['age']==0]
    line('First job after an update to a prior policy',revised)
    line('Used the old city on that job (lower is better)',revised,'old_choice')
    lines = [f'# Results after night {through}', '', f"Seeds {', '.join(map(str,seeds))}. Each row reports accuracy unless labeled otherwise. Chance is 25% on the four choices.", '',
        *table, '', '## Paired job decisions by seed', '',
        '| Seed | Weights vs base | Weights vs files | Both vs files |',
        '|---|---:|---:|---:|']
    for seed in seeds + [None]:
        jobs = [p for (s,d,k,_),p in by_pair.items() if k=='job' and d==through and s in ([seed] if seed is not None else seeds)]
        cells = []
        for a,b in [('weights','base'),('weights','files'),('both','files')]:
            diff = [p[a]['correct']-p[b]['correct'] for p in jobs]
            cells.append(f"{100*mean(diff):+.1f} pp (wins {diff.count(1)}, losses {diff.count(-1)})")
        lines.append('| '+('Pooled' if seed is None else str(seed))+' | '+' | '.join(cells)+' |')
    lines += ['', 'These comparisons reuse the same base model. The independent randomizations are the seeds. Repeated probes and nights within a seed share an adapter.', '',
              '## Compute', '', f"Training took {sum(s['train']['seconds'] for s in stats):.1f} s across all seeds. "
              f"Training and main evaluation together took {sum(s['seconds'] for s in stats):.1f} s, excluding startup, downloads and optional tests. "
              f"Peak process RSS reached {max(s['peak_rss_mib'] for s in stats):.0f} MiB.",'',
              '| Arm | Mean input tokens per job on last night | All evaluation seconds |',
              '|---|---:|---:|']
    for a in ARMS:
        cost = mean(q['tokens'] for q in final if q['kind']=='job' and q['arm']==a)
        sec = sum(s['arms'][a]['seconds'] for s in stats)
        lines.append(f'| {a} | {cost:.1f} | {sec:.1f} |')
    if (out/'stress.csv').exists() and through==7:
        with (out/'stress.csv').open(newline='') as f:
            stress = list(csv.DictReader(f))
        lines += ['','## Exploratory checks','','Each three-note case has three placements of the same target and distractors. The before-update check loads the previous checkpoint for the 12 changes per seed.', '',
                  '| Case | Arm | Decisions | Correct | Chose prior city on revised cases |','|---|---|---:|---:|---:|']
        for test in ('clutter','before'):
            for a in ('files','both','weights'):
                for pos in (['','1','2','3'] if test=='clutter' else ['']):
                    batch = [r for r in stress if r['test']==test and r['arm']==a and (not pos or r['position']==pos)]
                    if batch:
                        acc = pct(mean(int(r['correct']) for r in batch))
                        stale = [int(r['stale']) for r in batch if r['stale']!='']
                        label = ('Before update' if test=='before' else ('Three notes, position '+pos if pos else 'Three notes, all'))
                        lines.append(f"| {label} | {a} | {len(batch)} | {acc} | {pct(mean(stale)) if stale else '–'} |")
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    with (out/'daily.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['night','seed','arm','kind','count','correct','accuracy','mean_tokens','mean_gold_probability'])
        for day in range(1,through+1):
            for s in seeds:
                for a in ARMS:
                    for k in KINDS:
                        group = [p[a] for (sd,d,kind,_),p in by_pair.items() if (sd,d,kind)==(s,day,k)]
                        w.writerow([day,s,a,k,len(group),sum(r['correct'] for r in group),
                                    *[mean(r[key] for r in group) for key in ['correct','tokens','prob']]])
    print('\n'.join(table))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default=Path('runs/week'),type=Path)
    parser.add_argument('--through',default=7,type=int,choices=range(1,8))
    args=parser.parse_args()
    summarize(args.out,args.through)
