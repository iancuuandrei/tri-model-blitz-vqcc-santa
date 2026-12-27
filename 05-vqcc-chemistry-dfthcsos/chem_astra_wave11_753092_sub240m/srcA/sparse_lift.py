# SPDX-License-Identifier: Apache-2.0
"""Selective parity constraints for sparse zero-parent slices in 3+8."""
from freeze import *
from itertools import combinations
def setup_checks(w,dead,k,r,both=False):
    _,B,_,_=setup()
    # Ignore the last three cells. The partial extension is solved later.
    rows,_=data(k,w);N=(1<<152)-1
    d=w[:,5*k:5*k+5]^(w[:,5*k-5:5*k] if k else 0)
    fixed=[a&N for a in B]
    holes=[];sparse=[];groups=[]
    for j in range(5):
        h=dead[:1216,5*k+j].copy()
        if both and k:h|=dead[:1216,5*k+j-5]
        part=[list(map(int,np.flatnonzero(h[l::8])))for l in range(8)]
        pivot=min(range(8),key=lambda l:len(part[l]))
        for l in range(8):
            if l==pivot:continue
            u=d[l:1216:8,j]^d[pivot:1216:8,j]
            v=[pack((u>>t)&1) for t in range(6)]
            fixed+=v[:2]
            if not part[l]:fixed+=v[2:]
            else:groups.append((j,l,part[l],v[2:]))
    K=perp(fixed,152)
    def proj(v):return sum(odd(v&x)<<i for i,x in enumerate(K))
    c=[(j,l,h,[proj(1<<p) for p in h],[proj(q)for q in vals])for j,l,h,vals in groups]
    return K,c,rows
def basis(w,dead,k,r,maxtry,both=False):
    K,g,rows=setup_checks(w,dead,k,r,both)
    report=dict(k=k,r=r,both=both,free=len(K),small=[len(h)for j,l,h,_,_ in g if len(h)<r])
    if len(K)<r:return report,None
    rng=Random(892301+41*k+23*r)
    # A sparse label with p<r editable banks needs an (r-p)-dimensional
    # annihilator. Rotate which checks carry those constraints, and solve
    # each check linearly in the high-space quotient.
    restricted=[v for v in g if len(v[2])<r]
    cost=sum((r-len(h))*(4+len(h))for j,l,h,_,_ in restricted)
    report['restricted_cost']=cost
    if cost>r*len(K)+10:return report,None
    for attempt in range(maxtry):
        S=[[]for _ in range(r)]
        rng.shuffle(restricted)
        for j,l,h,maph,m in restricted:
            idx=sorted(range(r),key=lambda t:len(S[t])+rng.random()*4)[:r-len(h)]
            for t in idx:S[t].extend(maph+m)
        Z=[perp(s,len(K))for s in S]
        if min(map(len,Z))==0:continue
        for tr in range(8 if attempt else 128):
            v=[mul(rng.randint(1,(1<<len(z))-1),z) for z in Z]
            if len(span(v))!=r:continue
            def col(p):return sum(odd(a&p)<<i for i,a in enumerate(v))
            ok=True
            for j,l,h,maph,m in restricted:
                if len(span([col(q)for q in maph]))!=len(h):
                    ok=False;break
            if not ok:continue
            checks=[mul(a,K)for a in v]
            H=[[]for _ in range(5)]
            for j in range(5):
                h=dead[:1216,5*k+j].copy()
                if both and k:h|=dead[:1216,5*k+j-5]
                H[j]=list(map(int,np.flatnonzero(h)))
            report['checked']=report.get('checked',0)+1
            ch=w.copy()
            for j in sorted(range(5),key=lambda j:len(H[j])):
                M=[]
                for a in H[j]:
                    b,l=divmod(a,8)
                    M.append((1<<(l-1) if l else 127)*sum(((x>>b)&1)<<(7*s) for s,x in enumerate(checks)))
                A=span(M)
                for t in range(2,6):
                    base=7*(6*j+t)
                    goal=sum(((mul(z>>1,rows)>>base)&127)<<(7*i)for i,z in enumerate(checks))
                    answer=solve(A,goal)
                    if answer is None:break
                    for idx in bits(answer):
                        a=H[j][idx];i=5*k+j
                        if not dead[a,i]:i-=5
                        assert dead[a,i]
                        ch[a,i]^=96 if t==5 else 1<<t
                else:continue
                break
            else:
                new,_=data(k,ch)
                assert all(not mul(z>>1,new)for z in checks)
                report.update(attempt=attempt,trial=tr,edited=int((ch!=w).sum()),rank=len(span(new[:-1])))
                return report,(ch,checks)
    return report,None
def attempt(source,k,r,folder,both=0,limit=16000):
    z=dict(np.load(source));w=z['angle_words'];dead=deadmask(w,z['tree_edges'])
    stat,result=basis(w,dead,k,r,limit,bool(both))
    print(stat,flush=True)
    dump(folder+'.search.json',stat)
    if not result:return
    ch,Z=result;assert np.array_equal(deadmask(ch,z['tree_edges']),dead)
    z['angle_words']=ch
    target=Path(folder);target.mkdir(exist_ok=True)
    np.savez(target/'factor.npz',**z)
    pair,stats=paired(k,ch,Z,615)
    dump(target/f'paired{k}.json',[pair,stats]);print('lift',stats['linear_rank'],flush=True)
if __name__=='__main__':attempt(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],*map(int,sys.argv[5:]))
