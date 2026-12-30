"""Exact integer Bellman lower certificates for a single-carry ripple game."""
from collections import deque
from pathlib import Path
import json

L=7
SCALE=1<<18
def options(s,C):
    # Bit j encodes nonlinear carry j. Node 0 is the affine incoming wire.
    h,p,g=s
    for j in range(1,L+1):
        x=1<<j
        if p&x:
            # HMR, with free local repayment if possible.
            absent=(h,p^x,g)
            debt=(h,p^x,g|x) if not ((p|1)&(x>>1)) else absent
            yield 0,absent,debt
        elif p.bit_count()<C and ((p|1)&(x>>1)):
            # First visit writes sum; subsequent visits restore the carry.
            # All lower debts with an accessible predecessor are settled.
            new=(max(j,h),p|x,g&~(x|(x<<1)))
            yield 1,new,new
        if g&x and j>=2 and ((p|1)&(x>>2)):
            # One two-step cubic phase, no clean wire.
            new=(h,p,g^x)
            yield 1,new,new

def bound(C):
    initial=(0,0,0)
    goal=(L,0,0)
    todo=deque([initial])
    idx={initial:0}
    out=[]
    while todo:
        s=todo.popleft()
        edges=[]
        for cost,a,b in ([] if s==goal else options(s,C)):
            for v in (a,b):
                if v not in idx:
                    idx[v]=len(idx)
                    todo.append(v)
            edges.append((cost*SCALE,idx[a],idx[b]))
        out.append(edges)
    assert goal in idx and all(es or i==idx[goal] for i,es in enumerate(out))
    values=[0]*len(out)
    sweeps=0
    while True:
        changed=False
        sweeps+=1
        for i in reversed(range(len(out))):
            if not out[i]: continue
            v=min(c+((values[l]+values[r])//2) for c,l,r in out[i])
            assert v>=values[i]
            if v>values[i]:
                values[i]=v
                changed=True
        if not changed: break
        assert sweeps<300
    assert values[idx[goal]]==0
    assert all(2*values[i]<=2*c+values[a]+values[b]
               for i,edges in enumerate(out) for c,a,b in edges)
    return dict(C=C,states=len(idx),edges=sum(map(len,out)),sweeps=sweeps,
        scale=SCALE,start_numerator=values[0],bound_with_top=1+values[0]/SCALE)
if __name__=='__main__':
    result=[bound(C) for C in (3,4)]
    print(result)
    Path(__file__).with_name('game.json').write_text(json.dumps(result,indent=2)+'\n')
