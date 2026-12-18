"""Render the local results as an offline HTML research note."""
from pathlib import Path
import csv,json,argparse
from statistics import mean
from analyze import load,ARMS,SPLITS,PRIMARY


def fmt(x):
    return ('%.1f%%'%(x*100)).replace('.0%','%')


def table(headers,body,bars=False):
    def cell(value):
        if type(value)==float:
            return fmt(value)+('<span class="bar"><i style="width:'+fmt(value)+'"></i></span>' if bars else '')
        return str(value)
    return '<table class="'+('bars' if bars else '')+'"><thead><tr>'+''.join(f'<th>{h}</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+cell(x)+'</td>' for x in row)+'</tr>' for row in body)+'</tbody></table>'


def report(root,dest):
    def data(name):
        with (root/'tables'/(name+'.csv')).open(newline='') as f:
            return list(csv.DictReader(f))
    seeds=[int(x['seed']) for x in data('runtime')]
    assert seeds
    summary={(x['arm'],x['split']):x for x in data('overall')}
    trials=[[] for s in SPLITS]
    scores={}
    for seed in seeds+['all']:
        if seed=='all':
            sub=summary
        else:
            sub={(x['arm'],x['split']):x for x in data('by_seed') if int(x['seed'])==seed}
            p=root/str(seed)
            cases=load(p/'cases.json')
            predictions=[load(p/(arm+'.json'))['results'] for arm in ARMS]
            for i in range(0,len(cases),2):
                x=cases[i]
                trial=[seed,' '.join(x['actions']).replace(' ','')]
                for j in (i,i+1):
                    trial.append([cases[j]['prompt'],''.join(cases[j]['result']),[pred[j]['chosen'] for pred in predictions]])
                trials[SPLITS.index(x['split'])].append(trial)
        scores[str(seed)]=[[{k:int(sub[a,s][k]) for k in ('n','exact','both','first_goal','second_goal','all_four')}
                           for a in ARMS] for s in SPLITS]
    def both(split,arm='sleep'):
        return int(summary[arm,split]['both'])
    def prop(split,arm='sleep'):
        return both(split,arm)/int(summary[arm,split]['pairs'])
    names=['Base','Files','Sleep','Both','Varied','Shuffle']
    titles=['New lists','New symbols','New tasks','Tasks + IDs','Six steps','Two phases','New rules']
    pack=dict(arms=names,splits=titles,scores=scores,trials=trials)
    seed_table=table(['Seed']+names,[[s]+[scores[str(s)][3][a]['both'] for a in range(6)] for s in seeds])
    cues={(x['arm'],x['mode']):int(x['both'])/int(x['pairs']) for x in data('cues')}
    cue_table=table(['Setting','Instruction','Base','Sleep'],
         [[h,q,cues['base',key],cues['sleep',key]] for h,q,key in [
            ('New','New','new_both'),('New','Familiar','familiar_cue'),
            ('Familiar','New','familiar_heading'),('Familiar','Familiar','familiar_both')]],True)
    def calc(rows):
        return sum(int(r['correct']) for r in rows)/sum(int(r['n']) for r in rows)
    def rate(cond,n,split='new_rule'):
        return calc([r for r in data('feedback') if r['condition']==cond and int(r['practice_per_rule'])==n and r['split']==split])
    feedback=table(['Practice per rule','Fresh model','Prior training'],
                  [[n,rate('cold',n),rate('warm',n)] for n in (0,8,24,48)],True)
    def retention(cond,split):
        return calc([r for r in data('retention') if r['condition']==cond and r['split']==split])
    replay=table(['Training','Earlier skills','New skills'],[
        ['Before practice',rate('warm',0,'new_list'),rate('warm',0)],
        ['New only',rate('warm',48,'new_list'),rate('warm',48)],
        ['75% new, 25% old',retention('rehearsal','new_list'),retention('rehearsal','new_rule')]],True)
    delta=(rate('warm',48)-rate('cold',48))*100
    def tries(cond):
        rows=[r for r in data('feedback') if r['condition']==cond and r['guesses']]
        return sum(int(r['guesses']) for r in rows)/sum(int(r['valid_steps']) for r in rows)
    efficiency=(f"After 48 examples per rule, the difference between prior training and a fresh start was {delta:+.1f} percentage points. "
                f"The agents averaged {tries('warm'):.2f} and {tries('cold'):.2f} guesses per accepted action, respectively. "
                "These counts include the successful attempt.")
    old=(retention('rehearsal','new_list')-rate('warm',48,'new_list'))*100
    new=(retention('rehearsal','new_rule')-rate('warm',48))*100
    conclusion=(f"Replacing a quarter of practice with older examples changed retention by {old:+.1f} percentage points "
                f"and accuracy on new skills by {new:+.1f} points. This measures the tradeoff at one point on the learning curve.")
    runtime=data('runtime')
    main_time=sum(float(x[k]) for x in runtime for k in ('fit_seconds','eval_seconds'))
    note=(f"The main runs used four PyTorch threads per worker. Main training and evaluation summed to {main_time/60:.1f} worker-minutes. "
          "Some runs overlapped on the same CPU host. This total excludes setup, additional diagnostic runs and the feedback study.")
    matched={r['arm']:fmt(int(r['both'])/int(r['pairs'])) for r in data('matched')}
    long=summary['sleep','longer']
    length=(f"<b>Length exposed a shortcut.</b> On six-step lists the four-step model completed {long['first_goal']} "
            f"of {long['pairs']} forward requests and {long['second_goal']} of {long['pairs']} reversals. "
            f"Training with varied lengths led to paired success on {both('longer','varied')} of {long['pairs']} six-step lists.")
    cuenote=(f"Changing only the instruction brought paired success from {fmt(cues['sleep','new_both'])} to "
             f"{fmt(cues['sleep','familiar_cue'])}. Changing only the heading yielded {fmt(cues['sleep','familiar_heading'])}. "
             "The model was sensitive to which words requested the action.")
    values=dict(LENGTH=length,CUENOTE=cuenote,DATA=json.dumps(pack,separators=(',',':')).replace('</','<\\/'),LIST=fmt(prop('new_list')),IDS=fmt(prop('new_ids')),
          FAR=fmt(prop(PRIMARY)),FARCOUNT=both(PRIMARY),BASECOUNT=both(PRIMARY,'base'),FILECOUNT=both(PRIMARY,'files'),
          SHUFCOUNT=both(PRIMARY,'shuffled'),SEED_OPTIONS=''.join(f'<option>{s}</option>' for s in seeds),
          SEED_SUMMARY=seed_table,MATCHED=matched['files_matched'],MATCHEDBOTH=matched['hybrid_matched'],CUES=cue_table,
          FEEDBACK=feedback,EFFICIENCY=efficiency,REPLAY=replay,CONCLUSION=conclusion,RUNTIME=note)
    template=Path('study.html').read_text()
    for key,value in values.items():
        template=template.replace('@@'+key+'@@',str(value))
    assert '@@' not in template
    dest.write_text(template)
    print(dest, len(template),'characters')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('replication'))
    p.add_argument('--html',type=Path,default=Path('Procedure_Study.html'))
    a=p.parse_args()
    report(a.out,a.html)
