from core import *
import statistics
def verified_programs(name,paths,reference=None):
    if reference is None:reference=programs()
    P=load()
    d={}
    for i,f in paths.items():
        rec=json.loads((ROOT/f).read_text(encoding='utf-8-sig')) if isinstance(f,(Path,str)) else f
        q=Graph(P[i],rec)
        d[i]=dict(length=len(rec),peak=q.peak,repeats=q.n-len(set(q.v)),reference=len(reference[i]),delta=len(rec)-len(reference[i]))
    pr={i:json.loads((ROOT/f).read_text(encoding='utf-8-sig')) if isinstance(f,(Path,str)) else f for i,f in paths.items()}
    fp=ROOT/f'evidence/{name}.csv'
    dump_programs(fp,pr)
    inp=ROOT/'data/cohort.csv'
    if set(paths)!=set(IDS):
       if set(paths)==set(P):inp=PUZZLES
       else:
          assert set(paths)<=set(P)
          inp=ROOT/f'evidence/{name}_input.csv'
          source=rows(PUZZLES);table(inp,[source[j] for j in pr])
    check=verify(fp,inp)
    return dict(name=name,rows=d,native=check,sum=sum(r['length'] for r in d.values()),delta=sum(r['delta'] for r in d.values()),
                wins=[i for i in d if d[i]['delta']<0])
def gate_full(name,pr):
    p=load();a=programs()
    assert set(pr)<=set(a)
    for i,rec in pr.items():Graph(p[i],rec)
    merged=a|pr;fp=ROOT/f'evidence/{name}_full.csv'
    dump_programs(fp,merged)
    r=verify(fp)
    assert r['puzzles']==1000 and r['score']==123778+sum(len(v)-len(a[i]) for i,v in pr.items())
    return r
def admit(changes,provenance):
    a=programs();P=load()
    assert all(0<=len(program)<len(a[i]) for i,program in changes.items()) and changes
    combined=a|changes
    assert len(combined)==1000 and sum(map(len,combined.values()))<123778
    for i in P:Graph(P[i],combined[i])
    staging=ROOT/'evidence/admission_test.csv'
    dump_programs(staging,combined)
    native=verify(staging)
    assert native['puzzles']==1000 and native['score']<123778
    final=ROOT/'submission_improved.csv'
    if final.exists():
        prior=verify(final);assert native['score']<=prior['score']
    final.write_bytes(staging.read_bytes())
    check=verify(final)
    assert check['submission_sha256']==native['submission_sha256']
    save('evidence/admission.json',dict(origins=provenance,original=digest(FRONTIER),test=native,final=check,rows={k:[len(a[k]),len(c)] for k,c in changes.items()}))
    return check
def stream(tag='stream'):
    A=programs();P=load();report={}
    for mode in ('solo','adjacent','pairs','mixed','joint'):
        arm='stream_'+mode
        trials=[]
        for j in range(8):
            paths={i:f'results/{i}_{tag}_{mode}_{j}.json' for i in IDS}
            trials.append(verified_programs(arm+'_'+str(j),paths,A))
        vals={i:json.loads((ROOT/f'results/{i}_{tag}_{mode}.json').read_text()) for i in IDS}
        for i in IDS:assert len(vals[i])==min(t['rows'][i]['length'] for t in trials)
        best=verified_programs(arm+'_portfolio',vals,A)
        best['full']=gate_full(arm,vals)
        report[mode]=dict(portfolio=best,trials=trials,mean=statistics.mean(t['sum'] for t in trials))
        print(mode,[t['sum'] for t in trials],'best',best['sum'],best['full']['score'],'wins',best['wins'],flush=True)
        save('evidence/stream.json',report)
if __name__=='__main__':stream()
