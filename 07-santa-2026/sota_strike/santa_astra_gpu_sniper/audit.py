"""Independently replay the delta journal, check campaign coverage and isolate solver gains."""
import csv, io, json, os, sys, hashlib
from pathlib import Path
import campaign as c
import run

def serialize(d):
    buf=io.StringIO(newline='')
    w=csv.writer(buf,lineterminator='\n')
    w.writerow(['id','program'])
    for k in c.cases:w.writerow([k,json.dumps(d[k],separators=(',',':'))])
    return buf.getvalue().encode('utf-8')

def digest(d):
    return hashlib.sha256(serialize(d)).hexdigest()

def proof(k,before,after):
    a=c.replay(k,before)
    b=c.replay(k,after)
    prior={e[-1] for e in a}
    new={e[-1] for e in b}
    # A destination must exist even when its value is a terminal target.
    live=set()
    peak=0
    for op,x,y,z in reversed(after):
        peak=max(peak,len(live|{z}))
        live.discard(z)
        live.update([x,y])
        peak=max(peak,len(live))
    assert peak<=c.cases[k][3]
    return {'id':k,'from':len(before),'to':len(after),'peak_live_with_destination':peak,
            'registers_addressed':max(max(row[1:]) for row in after)+1,
            'removed_outputs':[str(e[-1]) for e in a if e[-1] not in new],
            'new_or_rewired':[f'{z} = {x} {op} {y}' for op,x,y,z in b if z not in prior or (op,x,y,z) not in a]}

def stats(name,first,last,fields,order):
    lines=[]
    with open(name+'.log',encoding='utf-8') as f:
        for line in f:
            if line.startswith(('CPU ','GPU ')):
                p=line.split()
                assert len(p)==len(fields)+4
                assert order[int(p[1])-1]==p[2]
                lines.append(p)
    assert sorted(int(row[1]) for row in lines)==list(range(first,last+1)),name
    return dict(first=first,last=last,rows=len(lines),nonempty=sum(int(r[3])>0 for r in lines),
        **{k:sum(int(r[i+3]) for r in lines) for i,k in enumerate(fields)},
        summed_row_seconds=round(sum(float(r[-1]) for r in lines),6),log_sha256=c.sha(Path(name+'.log')))

def main():
    if not __debug__:raise RuntimeError('run without -O')
    run.load_all()
    assert c.sha(c.official)=='b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428'
    summary={'input_sha256':c.sha(c.official),'verifier_sha256':c.sha(c.exe),'sources':{}}
    for path,d in ((c.primary,c.ref),(c.second,c.sec),(c.aux,c.other)):
        score=sum(map(len,d.values()))
        c.gate(path,score)
        summary['sources'][path.name]={'sha256':c.sha(path),'score':score}
    def gap(k):return len(c.ref[k])-len(set(c.cases[k][1])-set(c.cases[k][0]))
    order=sorted(c.cases,key=lambda k:(-gap(k),k))
    seed={k:min((c.ref[k],c.sec[k],c.other[k]),key=len) for k in c.cases}
    assert sum(map(len,seed.values()))==123780
    with open('cases.txt') as fixture,open('rank.csv',newline='') as rank:
        ranking=list(csv.DictReader(rank))
        assert len(ranking)==len(order)==1000
        for i,k in enumerate(order):
            s,t,L,r=c.cases[k]
            assert r<=48
            header=[k,L,r,len(s),len(t),len(seed[k]),*s,*t]
            assert next(fixture).split()==list(map(str,header))
            assert list(ranking[i].values())==list(map(str,[i+1,k,len(c.ref[k]),len(c.ref[k])-gap(k),gap(k),len(seed[k])]))
            for op,x,y,z in c.replay(k,seed[k]):
                assert next(fixture).split()==[op,str(x),str(y),str(z)]
        assert not fixture.read().strip()
    summary['seed']={'score':123780,'submission_sha256':digest(seed),'cases_sha256':c.sha(Path('cases.txt')),'rank_sha256':c.sha(Path('rank.csv'))}
    cur=dict(c.ref)
    only=dict(c.ref)
    steps=[]
    for line in Path('admissions.jsonl').read_text(encoding='utf-8').splitlines():
        note=json.loads(line)
        k,p,source=note['id'],note['program'],note['source']
        assert len(cur[k])==note['from']>note['to']==len(p)
        c.replay(k,p)
        if source.startswith('yeshenyue/'):
            assert p=={'best_verified.csv':c.sec,'merged_best_v1.csv':c.other}[source.split('/')[-1]][k]
        else:
            assert source.startswith('sniper/')
            assert len(p)<len(seed[k])
            only[k]=p
        cur[k]=p
        score=sum(map(len,cur.values()))
        assert 'VERIFIED puzzles=1000 score='+str(score)+' ' in note['verify']
        assert 'submission_sha256='+digest(cur) in note['verify']
        steps.append(dict(id=k,rank=order.index(k)+1,source=source,previous=note['from'],length=len(p),total=score))
    assert cur==c.best
    assert all(len(cur[k])<=len(c.ref[k]) for k in cur)
    assert c.sha(c.out)==digest(cur)
    for k,p in cur.items():c.replay(k,p)
    summary['admissions']=steps
    summary['solver_proofs']=[proof(k,seed[k],cur[k]) for k in order if len(cur[k])<len(seed[k])]
    summary['passes']={}
    for name in ['cpu','gpu','deep','gpu_tail','deep_tail','cpu_tail','expanded','reproduced']:
        if '--interim' in sys.argv and name=='expanded':continue
        if not Path(name+'.log').exists():continue
        fields=(['cones','probes','hits','saved'] if name.startswith('cpu') else ['cones','unordered_pair_pairs','hits','saved'] if name=='expanded' else ['cones','deep_cones','base_grid_inputs','hits','saved'])
        lo,hi=(301,1000) if name.endswith('_tail') else (1,300)
        if name=='reproduced':lo=hi=order.index('scored_0179')+1
        summary['passes'][name]=stats(name,lo,hi,fields,order)
    path=Path('submission_search_only.csv')
    tmp=Path('search-only.tmp.csv')
    tmp.write_bytes(serialize(only))
    score=sum(map(len,only.values()))
    c.gate(tmp,score)
    os.replace(tmp,path)
    Path('verify_search_only.txt').write_text(c.gate(path,score),encoding='utf-8')
    summary['search_only']={'score':score,'sha256':c.sha(path),'rows_changed':sum(c.ref[k]!=only[k] for k in only)}
    total=sum(map(len,cur.values()))
    assert score<123788 and total<=score
    c.report()
    summary['final']={'score':total,'sha256':c.sha(c.out),'rows_changed':sum(c.ref[k]!=cur[k] for k in cur)}
    Path('campaign_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('Verified all journal entries, rank ordering, search inputs and all 1000 final programs.')
    print('Directly on the 123788 baseline:',score)
if __name__=='__main__':main()
