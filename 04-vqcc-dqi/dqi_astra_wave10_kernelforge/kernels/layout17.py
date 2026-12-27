# SPDX-License-Identifier: Apache-2.0
"""Search live subspaces with exact mask payments via arbitrary quadratic relations."""
from pathlib import Path
import sys
from itertools import combinations
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'folded'))
import test_arithmetic as ta
from inverse17 import GATES
from inverse19 import geometry
from tower_inverse import quadratic_basis
from half_search import lin,pack,rref,rowrep
X,W,C,D=[pack(i) for i in range(4)]
Z=[u^v for u,v in zip(C,D)]+D
R=[lin(X[:3],u)&lin(X[3:],v) for u,v in geometry()[2]]
S=X+W+R
G=[(lin(S,l),lin(S,r)) for l,r,w in GATES]
P=[a&b for a,b in G]
def dual(values):
    b={}
    for i,x in enumerate(values):
        m=1<<i
        while x:
            k=x.bit_length()-1
            if k not in b:b[k]=(x,m);break
            y,d=b[k];x^=y;m^=d
    def coeff(x):
        m=0
        while x:
            k=x.bit_length()-1
            if k not in b:return None
            y,d=b[k];x^=y;m^=d
        return m
    return coeff
def extend(rows,other):
    out=list(rows)
    for v in other:
        if rowrep(v,out) is None:out.append(v)
    return out
def partial(m):
    return [t^lin(P,sum(1<<j for j,(_,_,v) in enumerate(GATES) if v>>i&1 and not m>>j&1)) for i,t in enumerate(Z)]
def keep(m,fixed):
    need=[g for i,t in enumerate(G) if not m>>i&1 for g in t]
    return list(rref(need+fixed+partial(m))) if m!=255 else Z+fixed
def transition(live,nxt,i,cap):
    a,b=G[i];p=P[i]
    if len(nxt)>cap:return
    q=dual(live+[p]);l=1<<len(live)
    if any(q(v)==None for v in nxt):return
    iout=[v for v in nxt if q(v)&l]
    assert iout
    pre=list(live);init=None
    if len(live)<cap:
        post=pre+[p];target=len(live);c=dual(pre);u,v=c(a),c(b)
    else:
        z=iout[0]
        pure=[t for t in nxt if t!=z and t not in iout]+[t^z for t in iout[1:]]
        required=list(rref(pure+[a,b]))
        target=len(required)
        if rowrep(z^p,required) is not None:return
        pre=extend(required+[z^p],live)
        assert len(pre)==len(live)
        init=[dual(live)(t) for t in pre]
        c=dual(required);u,v=c(a),c(b)
        post=list(pre);post[target]=z
    assert u and v
    # Keep a complementary basis adapted to quadratic repayment.
    full=list(nxt)
    while len(full)<len(post):
        extra=extend(full,post)[len(full):]
        assert extra
        check=dual(X+full+[a&b for a,b in combinations(full,2)])
        for z in extra:
            if check(z) is not None:full.append(z);break
        else:
            # Search the intersection when no individual pivot is repayable.
            have=X+full+[a&b for a,b in combinations(full,2)]; t=None
            for z in extra:
                ans=rowrep(z,have)
                if ans is not None:
                    t=z^lin(have[len(X)+len(full)+len(full)*(len(full)-1)//2:],ans[0]>>(len(X)+len(full)+len(full)*(len(full)-1)//2));break
                have.append(z)
            if t is None:return
            full.append(t)
    assert len(full)==len(post)
    c=dual(post)
    mat=[c(o) for o in full]
    erase=[]
    while len(full)>len(nxt):
        # If necessary, erase one of the other unused registers first.
        for j in reversed(range(len(nxt),len(full))):
            stay=full[:j]+full[j+1:]
            q=dual(X+stay+[a&b for a,b in combinations(stay,2)])(full[j])
            if q is not None:
                erase.append((j,q))
                full=stay;break
        else:return
    return init,(u,v,1<<target),mat,erase
def solve(k,cap,verbose=False):
 fixed=[w for i,w in enumerate(W+X) if k>>i&1]
 dp={0:([],[15])}; states=[S]+[keep(i,fixed) for i in range(1,256)]
 for m in range(1,256):
    if len(states[m])>cap:continue
    for i in range(8):
        if not (m>>i&1 and m^(1<<i) in dp):continue
        prev=m^(1<<i);order,cuts=dp[prev]
        steps=transition(states[prev],states[m],i,cap)
        if steps is None:continue
        dp[m]=(order+[i],cuts+[len(states[m])]);break
 if verbose:print('dp',cap,k,len(dp),max(p.bit_count() for p in dp),dp.get(255))
 return dp.get(255)
if __name__=='__main__':
 assert list(geometry()[0])==list(quadratic_basis(6)['to_tower'])
 for cap in (15,16,17,18):
    for k in (0,7,511,56,504):
        solve(k,cap,True)