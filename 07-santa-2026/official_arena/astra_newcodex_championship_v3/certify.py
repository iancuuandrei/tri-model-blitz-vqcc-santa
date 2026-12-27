"""Certify a strict, monotone prefix of the search and publish its last checkpoint."""
import argparse, csv, json, statistics, re, subprocess, shutil, collections
from pathlib import Path
from ledger import HERE, ROOT, P, W, S, sha, audit, save, group, programs, rows
VER=ROOT/'target/release/elf-calc.exe'
REPORT=HERE/'results_championship_v3.json'
DEFAULT_STAGES=['donor_min','initial','pilot','round1','refreshed','extracted','round2','wide','deep','annealed','bridge','refreshed2','swap','refine','swap2','bridge2','deep2','archived','cross','triples','wider','polish','restart','exchange','finish']
def verify(f):
    r=subprocess.run([str(VER),'verify','--input',str(P),'--submission',str(f)],check=True,text=True,capture_output=True)
    match=re.search(r'VERIFIED puzzles=(\d+) score=(\d+) coverage=InitialAndWrites input_sha256=([a-f0-9]{64}) submission_sha256=([a-f0-9]{64})',r.stdout)
    assert match and int(match[1])==1000 and match[3]==sha(P) and match[4]==sha(f)
    assert 'lower_bound=26898' in r.stdout
    return int(match[2]),r.stdout
def counts(path):
    c={}
    with open(path,newline='',encoding='utf-8-sig') as h:
        f=csv.DictReader(h,strict=True)
        assert f.fieldnames==['id','program']
        for r in f:
            k=r['id'];assert k not in c
            c[k]=r['program'].count('[')-1
    assert len(c)==1000 and min(c.values())>=0
    return c
def changes(old,new):
    assert set(old)==set(new)
    delta=[v-new[k] for k,v in old.items()]
    return dict(score=sum(new.values()),saved=sum(delta),improved=sum(v>0 for v in delta),tied=delta.count(0),regressed=sum(v<0 for v in delta))
def summarize_search(name,hot):
    file=HERE/f'{name}.tsv'
    if not file.exists():return {}
    with open(file,encoding='utf-8',newline='') as h:table=list(csv.DictReader(h,delimiter='\t'))
    assert set(r['id'] for r in table)==hot and len(table)==len(hot)
    totals={k:sum(int(r[k]) for r in table) for k in ('millis','calls','jumps','hubs','features')}
    peaks=[int(r['f2_peak']) for r in table]
    return dict(scheduled_rows=len(table),outside_queue=0,worker_elapsed_ms=totals.pop('millis'),
                **totals,median_of_row_peaks=int(statistics.median(peaks)),maximum_of_row_peaks=max(peaks),
                peaks_500k_to_1m=sum(500000<=v<=1000000 for v in peaks))
def run(stages):
    profile=json.loads((HERE/'profile.json').read_text())
    assert profile['warm_sha256']==sha(W) and profile['input_sha256']==sha(P)
    inputs=rows(P);info=rows(HERE/'profile.csv');base=counts(W)
    assert len(inputs)==len(info)==1000 and sum(base.values())==153964
    ids=[q['id'] for q in inputs]
    assert list(base)==ids==[x['id'] for x in info]
    hot={x['id'] for x in info if int(x['hot'])}
    assert len(hot)==661
    previous=base.copy(); best_source={k:'warm' for k in base};chain=[]
    for name in stages:
        assert re.fullmatch('[a-z0-9_]+',name)
        source=HERE/f'{name}.csv';c=counts(source)
        assert list(c)==ids
        delta=changes(previous,c)
        assert delta['regressed']==0,(name,delta)
        for k in c:
            if c[k]<previous[k]:best_source[k]=name
        m=summarize_search(name,hot)
        chain.append(dict(stage=name,**delta,sha256=sha(source),search=m))
        previous=c
    src=HERE/(stages[-1]+'.csv')
    candidate=programs(src);assert list(candidate)==ids
    donor_min=base.copy();ds=[]
    for name in ('astra_a','astra_b','alien','mitm_live','radix','refresh1','refresh2','mitm_archive'):
        if name=='mitm_archive' and 'archived' not in stages:continue
        if name=='refresh1' and 'refreshed' not in stages:continue
        if name=='refresh2' and 'refreshed2' not in stages:continue
        f=HERE/f'donors/{name}.csv'
        score,_=verify(f);c=counts(f)
        assert set(c)==set(ids) and sum(c.values())==score
        donor_min={k:min(donor_min[k],c[k]) for k in ids}
        ds.append(dict(name=name,file='donors/'+f.name,score=score,sha256=sha(f)))
    record=[];operation_widths=collections.Counter()
    for q,r in zip(inputs,info):
        k=q['id']
        a=audit(q,candidate[k],operation_widths)
        assert a['ops']==previous[k]<=base[k]==int(r['ops'])
        assert a['lb']==int(r['lb']) and a['targets']==int(r['targets'])
        record.append(dict(id=k,family=r['family'],band=int(r['band']),max_bits=int(r['max_bits']),hot=int(r['hot']),
            targets=a['targets'],lb=a['lb'],ops=base[k],gap5=int(r['gap5']),new=a['ops'],saved=base[k]-a['ops'],
            improved=int(a['ops']<base[k]),donor_min=donor_min[k],last_improvement=best_source[k],
            add=a['add'],sub=a['sub'],mul=a['mul'],div=a['div'],repeat=a['repeat'],helpers=a['helpers']))
    vs=changes(base,previous);vs_donors=changes(donor_min,previous)
    assert vs['regressed']==vs_donors['regressed']==0
    ops={k:sum(r[k] for r in record) for k in ('add','sub','mul','div','repeat','helpers')}
    assert sum(ops[k] for k in ('add','sub','mul','div'))==vs['score']==sum(operation_widths.values())
    assert vs['score']-ops['helpers']==26898
    tmp=HERE/'validated.tmp.csv';shutil.copyfile(src,tmp)
    score,log=verify(tmp);assert score==vs['score']
    if S.exists():
        old=counts(S)
        assert changes(old,previous)['regressed']==0,'refusing to overwrite an improved answer'
    tmp.replace(S);score,log=verify(S);assert score==vs['score'] and sha(S)==sha(src)
    (HERE/'verify_championship_v3.log').write_text(log,encoding='utf-8')
    save('per_puzzle.csv',record)
    groups=group(record,['family','band']);save('final_groups.csv',groups)
    fits=[]
    for f in ('warm_fit.txt','round1_fit.txt'):
        if (HERE/f).exists():fits.append(dict(filename=f,sha256=sha(HERE/f),description=(HERE/f).read_text().splitlines()[-1]))
    report=dict(submission=S.name,submission_sha256=sha(S),input_sha256=sha(P),
        warm_sha256=sha(W),puzzles=len(inputs),targets=sum(r['targets'] for r in record),
        lower_bound=sum(r['lb'] for r in record),invalid_rows=0,verified=True,header=['id','program'],
        coverage='InitialAndWrites',official_verifier=log.strip(),threads=6,score=score,warm_score=sum(base.values()),
        vs_warm=vs,percent_saved=round(100*vs['saved']/sum(base.values()),5),
        operations_per_target=round(score/26902,6),operation_counts=ops,
        goals=[dict(threshold=n,strictly_below=score<n,above_threshold=max(0,score-n),needed_to_beat=max(0,score-n+1)) for n in (132000,130000,123790,118811)],
        donor_files=ds,donor_min_including_warm=sum(donor_min.values()),vs_donor_min=vs_donors,stages=chain,
        executables={rev:sha(HERE/(rev+'.exe')) for rev in ('pilot','r1','r2','r3','r4','r5','r6') if (HERE/(rev+'.exe')).exists()},
        models=fits,profile=profile,queue_rule='5*warm_ops > 22*targets, descending positive difference',
        family_label_source='Inferred from practice examples. Scored input has no family labels.',
        search_target_ids=len(hot),per_family=group(record,['family']),per_family_and_max_bit_band=groups,
        final_bit_width_counts={str(b):sum(v for (width,_,_),v in operation_widths.items() if width==b) for b in sorted({k[0] for k in operation_widths})})
    final=HERE/'report.tmp.json';final.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');final.replace(REPORT)
    print(log.strip());print('vs warm',vs,'vs donor minimum',vs_donors)
    print('verified chain',[(x['stage'],x['score']) for x in chain])
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--until',choices=DEFAULT_STAGES)
    args.add_argument('--stages',nargs='+')
    opts=args.parse_args()
    stages=opts.stages or (DEFAULT_STAGES[:DEFAULT_STAGES.index(opts.until)+1] if opts.until else DEFAULT_STAGES)
    run(stages)
