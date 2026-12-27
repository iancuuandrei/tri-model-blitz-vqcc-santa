# SPDX-License-Identifier: Apache-2.0
"""Conditional rank reduction and a small rank-completion solver for b=5."""
from alternate47 import *
from material import encode
from functools import lru_cache
@lru_cache(None)
def rankfn():return CDLL(str(Path('complete.dll').resolve())).complete
def compact(t,sl,V,P,rng,limit=80000):
    H=[[a for a in t.holes[i] if a%16>=3 or not odd(toggle(a)[2]&V)] for i in sl]
    X=[t.X[t.J[i]] for i in sl]
    need=sum(odd(V&t.p[t.J[i]])<<j for j,i in enumerate(sl))
    w=max(range(5),key=lambda j:len(H[j]))
    maps=[0]*5
    # Remove the high space spanned by the four fixed outputs. Typically
    # the fifth matrix now lives in a 15 by 15 square. Quotient out the
    # entire pool of old products and available single-cell movements.
    K=perp([y for j,x in enumerate(X)if j!=w for y in x],75)
    d=len(K)
    if d>17:return
    def proj(x):return sum(odd(x&m)<<j for j,m in enumerate(K))
    def contract(x):return sum(proj(v)<<(i*d)for i,v in enumerate(x))
    M=[contract(matrix(f)) for f in P]+[contract(matrix(toggle(a))) for a in H[w]]
    rhs=contract(X[w]);S=span(M);codim=15*d-len(S)
    if codim>126:return
    T={i:(x,0)for i,(x,_)in S.items()}
    for j in range(15*d):
        if j not in S:add(T,1<<j,1<<(len(T)-len(S)))
    inputs=words128([solve(T,1<<j)for j in range(15*d)]+[solve(T,rhs)])
    for cost in (31,32,33,34):
        r=2*cost-75+d
        if not (1<=r and r*d<=120) or codim>r*d+18:continue
        for trial in range(3):
            result=(c_uint32*16)()
            it=rankfn()(d,r,limit,inputs,c_uint64(rng.getrandbits(63)),result)
            if not it:continue
            R=rhs
            for i in range(r):
                R^=sum(result[2*i+1]<<(j*d) for j in bits(result[2*i]))
            mask=solve(S,R);assert mask!=None
            Y=[x.copy() for x in X];goal=need
            maps[w]=mask
            for i in bits(mask):
                if i<len(P):
                    p=P[i];goal^=odd(V&p[2]&p[3])<<w
                else:
                    a=H[w][i-len(P)];p=toggle(a)
                    if a%16==0:goal^=odd(V&p[2])<<w
                for j,v in enumerate(matrix(p)):Y[w][j]^=v
            rows=transpose([v for col in Y for v in col]);rows.append(mul(V&U,rows))
            assert len(span(rows))<=cost*2
            for ts,m,meta in pairs(rows,15,5,V,rng,count=170,dmax=75-cost*2):
                if m!=goal:continue
                verify_matrix(ts,Y,V,goal)
                meta.update(indices=sl,products=len(ts),small_rank=r,dimension=d,codim=codim,trials=it)
                return ts,maps,H,meta
def optimize(t,seed):
    rng=Random(seed);V=t.parity(rng)
    idx=sorted(range(t.b),key=lambda j:len(t.holes[j])+rng.random())
    # Partition the rich slots between the last two groups. Each needs
    # one highly adjustable output to absorb the residual row conditions.
    tail=idx[12:]
    if t.b==23:
        rest=tail[-2:]
        body=tail[:-2];rng.shuffle(body)
        idx[12:]=body[-5:]+[rest[0]]+body[:-5]+[rest[1]]
    else:idx[12:]=tail[4:10]+tail[:4]+tail[10:]
    P=[];edits=[];groups=[]
    for a in range(0,t.b,6):
        sl=idx[a:a+6]
        if a<12:
            for z in range(8):
                stop=12 if z<3 else 15
                sub=idx[a:stop];rng.shuffle(sub);idx[a:stop]=sub;sl=idx[a:a+6]
                hit=block(t,sl,V,P,rng,0)
                if hit:break
        else:
            if len(sl)==5:hit=compact(t,sl,V,P,rng)
            else:hit=alternate(t,sl,V,P,rng)
            if not hit:hit=block(t,sl,V,P,rng,a//6)
        if not hit:return
        ts,maps,H,meta=hit;groups.append(meta)
        labels=[t.F[j]for j in sl]
        for j,m in enumerate(maps):
            for i in bits(m):
                if i<len(P):P[i]=(*P[i][:-1],P[i][-1]^labels[j])
                else:edits.append((H[j][i-len(P)],labels[j]))
        P.extend((y,z,h,g,mul(f,labels)) for y,z,h,g,f in ts)
    return dict(k=t.k,projection=V,seed=seed,groups=groups,terms=P,edits=edits)
def build(dest,runs,ksel):
    root=Path(dest);root.mkdir(exist_ok=True)
    z=dict(np.load(os.environ.get('LOAD_NPZ','guarded.npz')));w=z['angle_words'];orig=w.copy()
    support=deadmask(w,z['tree_edges']);dead=support.copy()
    if os.environ.get('FIXED'):dead[:]=False
    stats=[]
    for k in ksel:
        both=dead.copy()
        if k-1 not in CODED:both[:,5*k:5*k+5]|=dead[:,5*k-5:5*k]
        t=Dataset(w,k,both);check(t)
        best=None
        for i in range(runs):
            r=optimize(t,77143+200*k+i)
            if r and (not best or len(r['terms'])<len(best['terms'])):
                best=r
                print('new',k,r['seed'],[x['products'] for x in r['groups']],len(r['terms']),flush=True)
                if len(r['terms'])<=(148 if t.b==24 else 143):break
        if not best:raise ValueError(('no solution',k))
        for a,f in best['edits']:
            for i in bits(f):
                j=5*k+i//7
                if not dead[a,j]:
                    assert k-1 not in CODED and dead[a,j-5]
                    j-=5
                w[a,j]^=1<<(i%7)
        (root/f'cover{k}.json').write_text(json.dumps(best)+'\n')
        info=encode(w,best,root/f'angle_k_{k}.plan')
        stats.append(info)
        print('DONE',k,info,flush=True)
    assert np.array_equal(deadmask(w,z['tree_edges']),support) and not np.any((orig!=w)&~dead)
    np.savez(root/'factor.npz',**z)
    print('cost',sum(x['ccx'] for x in stats),int((orig!=w).sum()))
    (root/'counts.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':build(sys.argv[1],int(sys.argv[2]),CODED if len(sys.argv)==3 else list(map(int,sys.argv[3:])))
