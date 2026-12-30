# SPDX-License-Identifier: Apache-2.0
from geometry import *
from paired39 import analyze
from residual39 import verify
from mitm import solve
from witnesses import values,refbits,digest,gates
from unknowns import terms
import itertools
def split():
    p=peel(cases[2]['terms']);assert len(p)==17
    # Discover an independent split with the first 8 terms on one side,
    # regardless of which raw masks give the same four-dimensional space.
    for index in itertools.combinations(range(17),8):
        A=[p[i]for i in index];B=[p[i]for i in range(17)if i not in index]
        if all(el(q)[0]==4 for q in (*zip(*A),*zip(*B))):break
    else:raise AssertionError
    assert all(el(q)[0]==8 for q in zip(*p))
    for z in range(3):
        q=ranks(A,z);m=ranks(B,z)
        assert sorted(q)==[0]+5*[3]+10*[4]and m==[0]+15*[4]
    # Enumerate bounds over every mixed column (u,v) and every other
    # high-part independent column (l,w). x,y are low,high tests on the
    # common kernel. Among the 64 pairs, y=0 exactly 4 or 8 times.
    par=[x.bit_count()&1 for x in range(16)]
    count=Counter()
    for u,v in itertools.product(range(1,16),repeat=2):
        for l,w in itertools.product(range(16),range(1,16)):
            if v==w:continue
            zero=sum((not par[u&x])and(not par[l&x]) for x in range(16))
            assert zero in (4,8)
            floor=4*sum(q)+4*(64-zero)+min(20,32-20)
            assert floor>14*32
            count[floor]+=1
    assert sum(count.values())==15*15*16*14
    assert sum(q)+min(5,8-5)>7*8 and len(A)==8
    # For B, parity forces an 8-term rival in each mode to have an
    # all-ones slice. Directly enumerate the even deviations from four.
    allowed=[]
    for i,j in itertools.combinations_with_replacement(range(1,16),2):
        row=m.copy();row[i]+=2;row[j]+=2
        if all(v<=0 and v%8==0 for v in W(row)[1:]):allowed.append(row)
    assert len(allowed)==15 and all(max(t)==8 for t in allowed)
    return dict(block8=list(index),pair_floor=count,limit=448,small_rank=8,full_rank=9,
        all_active=len(allowed),proof='Two all-active contractions sum every third factor to zero by even parity. This contradicts invertibility.')
def main():
    report={}
    for i,row0 in enumerate(cases):
        line=(prior/'common/widebank.txt').read_text().splitlines()[row0['parent']]
        a=terms(line.split()[4:])
        assert len(a)==42 and values('mul12',a)==refbits['mul12']
        assert gates('mul12',a,refbits['mul12'])==(36,42)
        assert row0['formula']==digest('mul12',a).hex()
        assert [list(a[j]) for j in row0['indices']]==row0['terms']
        t=peel(row0['terms'])
        assert len(t)==row0['core_size']
        if i==2:detail=split()
        else:
            assert solve(i)['profiles']==list(map(tuple,profiles[i]))
            assert len(profiles[i])==15
            p=analyze(i,*tensor(i),profiles[i]);v=verify(i,p)
            assert v['equal']==p['verdicts']['survive'] and p['verdicts']['defect']==0
            detail=dict(profiles=len(profiles[i]),b_independent=p['verdicts'],unchanged=v['equal'])
        report[i]=dict(parent=row0['parent'],k=row0['k'],rank=len(t)+row0['k']-row0['core_size'],detail=detail)
    print('VERIFIED',len(report),'exact local ranks',flush=True)
    save(res/'rank39.json',dict(VERIFIED=report,scope='No assertion on global optimality. Parent and fixed windows checked in the original coordinates.'))
if __name__=='__main__':main()
