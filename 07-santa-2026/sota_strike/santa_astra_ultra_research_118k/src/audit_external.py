"""Independent replay of legal outputs in specialist subdirectories."""
from core import *
def verify_group(paths,P,A,group,save_as=True):
    out=[]
    for f in paths:
        q=programs(f)
        ids=list(q)
        if set(ids)==set(P):inp=PUZZLES
        elif set(ids)==set(IDS):inp=ROOT/'data/cohort.csv'
        else:
            assert set(q)<=set(P)
            path=ROOT/f'data/{group}_{f.stem}_test.csv';pp=rows(PUZZLES)
            table(path,[pp[i] for i in q]);inp=path
        native=verify(f,inp)
        rows0={};deltas=[]
        for i in ids:
            if i not in IDS and q[i]==A[i]:continue
            g=Graph(P[i],q[i]);a=len(A[i])
            rows0[i]=dict(length=len(q[i]),frontier=a,delta=len(q[i])-a,unchanged=A[i]==q[i],peak_write=g.peak,recomputed=g.n-len(set(g.v)))
            deltas.append(len(q[i])-a)
        ids12=[i for i in IDS if i in q]
        assert sum(deltas)==native['score']-sum(len(A[i]) for i in ids)
        sub=sum(len(q[i]) for i in ids12)
        z=dict(path=str(f.relative_to(ROOT)),native=native,diagnostic_total=sub,per_puzzle=rows0,wins=[i for i,x in rows0.items() if x['delta']<0],
           unchanged=[i for i in ids12 if A[i]==q[i]],off_panel=[i for i in rows0 if i not in IDS])
        print(group,f.name,native['score'],sub,len(z['unchanged']),len(z['wins']),z['off_panel'][:5],flush=True);out.append(z)
    if save_as:save('evidence/'+group+'_recheck.json',out)
    return out
if __name__=='__main__':
    P=load();A=programs()
    if len(sys.argv)>1:
        verify_group([ROOT/p for p in sys.argv[2:]],P,A,sys.argv[1])
    else:
        verify_group(sorted((ROOT/'neon'/'candidates').glob('cand_*.csv')),P,A,'neon_r1')
        verify_group(sorted((ROOT/'neon'/'candidates_seedcheck').glob('cand_*.csv')),P,A,'neon_r1_shift')

