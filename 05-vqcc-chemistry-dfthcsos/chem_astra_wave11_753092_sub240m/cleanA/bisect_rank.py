# SPDX-License-Identifier: Apache-2.0
"""Joint rank reduction on projected address matrices.
A whole set of prior fans and admissible dead cells is variable. Fit common
checks across output projections, then complete each in a shrinking quotient."""
from synth import *
from collections import Counter
import itertools
@lru_cache(None)
def kernel47():
    z=CDLL(str(Path('bipolar.dll').resolve())).sieve
    z.argtypes=[c_int,POINTER(c_int),POINTER(c_uint64),c_int,c_int,POINTER(c_uint32),c_uint64,POINTER(c_uint64),POINTER(c_int)]
    return z

def flexible(t,ids,V,P,rng,cap,common,overlap,budget=30,restrict_idx=0,debug=0):
    b=len(ids)
    H0={i:[x for x in t.holes[i] if x%16>=3 or not odd(toggle(x)[2]&V)] for i in ids}
    sl=sorted(ids,key=lambda i:len(H0[i]),reverse=True)
    if restrict_idx==2 and overlap<b:sl=sl[1:]+sl[:1]
    sl=sl[:overlap][::-1]+sl[overlap:][::-1]
    if restrict_idx==1:
        sl=sl[:overlap]+sl[overlap:][::-1]
    H=[H0[i] for i in sl];X=[t.X[t.J[i]]for i in sl]
    need=sum(odd(V&t.p[t.J[i]])<<j for j,i in enumerate(sl))
    PP=[matrix(f) for f in P]
    M=[PP+[matrix(toggle(u))for u in holes]+[x] for x,holes in zip(X,H)]
    data=words128([r for m in M for col in m for r in col])
    start=[0]
    for m in M:start.append(start[-1]+len(m))
    offsets=(c_int*(b+1))(*start);out=(c_uint64*(b*6))();log=(c_int*b)()
    perms=contractions(P,H[:overlap] if overlap and not common else H,rng,count=192)
    stats=Counter()
    for it in range(budget):
        vs=[32767 if it%4==0 else perms[(it-1)%192],rng.randint(1,32766),rng.randint(1,32766)]
        if len(span(vs))!=3:continue
        flags=[(v,(1<<b)-1)for v in vs[:common]]
        if overlap:flags.append((vs[common],(1<<overlap)-1))
        flagv=(c_uint32*(2*len(flags)))(*(v for f in flags for v in f))
        rank=kernel47()(b,offsets,data,cap,len(flags),flagv,rng.getrandbits(63),out,log)
        stats[rank]+=1
        if rank<=0:continue
        masks=[sum(int(out[6*j+i])<<(64*i)for i in range(6)) for j in range(b)]
        Y=[x.copy() for x in X];goal=need
        for j,mask in enumerate(masks):
            for i in bits(mask):
                if i<len(P):goal^=odd(P[i][2]&P[i][3]&V)<<j
                else:
                    addr=H[j][i-len(P)]
                    if addr%16==0:goal^=odd(V&toggle(addr)[2])<<j
                for l,v in enumerate(M[j][i]):Y[j][l]^=v
        Q=perp(vs[:common],15);n=len(Q)
        rows=transpose([v for col in Y for v in col])
        if common:
            T=span(Q)
            rows=[sum(solve(T,(v>>(15*j))&32767)<<(n*j) for j in range(b)) for v in rows]
        rows.append(mul(V&U,rows))
        if n*b-2*cap+(rank<2*cap)>19:continue
        for ts,m,meta in pairs(rows,n,b,V,rng,count=315,dmax=n*b-2*cap):
            stats['cover']+=1
            if goal!=m:continue
            val=[(mul(y,Q),mul(z,Q),h,g,f) for y,z,h,g,f in ts]
            verify_matrix(val,Y,V,goal)
            meta.update(indices=sl,products=len(ts),ladder=list(log),flags=flags,attempt=it)
            return val,masks,H,meta
        if stats['cover']>640:break
        if it>8 and sum(v for u,v in stats.items()if u and u!='cover')>=8:break
    if debug:print('miss',len(P),cap,common,overlap,list(map(len,H)),stats,list(log),flush=True)

def find(t,seed,debug=0):
    rng=Random(seed);V=t.parity(rng)
    idx=sorted(range(t.b),key=lambda j:len(t.holes[j])+rng.random())
    # Bias stage two toward the cells supporting a contraction of all
    # six outputs, leaving the strongest final column free when possible.
    if seed%4==1:idx[8:]=idx[12:16]+idx[8:12]+idx[16:]
    if seed%4==2:idx[7:]=idx[14:19]+idx[7:14]+idx[19:]
    if seed%4==3:idx[11:]=idx[12:17]+idx[11:12]+idx[17:]
    P=[];edits=[];groups=[]
    for a in range(0,t.b,6):
        sl=idx[a:a+6];hit=None;options=[]
        if a==6:options=[(37,0,4,36),(37,0,3,20)]
        if a==12:options=[(35,1,3,30),(35,1,2,20),(36,1,0,30),(36,0,5,25)]
        if a==18:
            if len(sl)==6:options=[(33,2,1,8),(33,1,5,10),(34,2,0,14),(34,1,5,54),(34,1,4,24),(35,1,4,12),(35,1,3,12),(35,1,2,10),(36,1,0,8)]
            else:options=[(28,1,2,10),(28,1,1,12),(29,1,0,18),(29,1,1,12),(29,0,5,14),(30,1,0,12),(30,0,4,10),(30,0,3,8)]
        for cap,n,e,T in options:
            hs=sorted((len(t.holes[i])for i in sl),reverse=True)
            if e and hs[e-1]+len(P)<75*(n+1)-5:continue
            if n>0 and hs[-1]+len(P)<75*n-8:continue
            hit=flexible(t,sl,V,P,rng,cap,n,e,T,seed%3,debug)
            if hit:break
        if not hit and a>=12 and len(sl)==6:hit=alternate(t,sl,V,P,rng,budget=10)
        if not hit:
            for z in range(6):
                if z:
                    sub=idx[a:a+8];rng.shuffle(sub);idx[a:a+8]=sub;sl=idx[a:a+6]
                hit=block(t,sl,V,P,rng,a//6)
                if hit:break
        if not hit:return
        combine(P,t,hit,edits,groups)
    return dict(k=t.k,projection=V,seed=seed,groups=groups,terms=P,edits=edits)
def test(ks,runs,debug=0):
    z,m=symmetry('guarded.npz');w=z['angle_words'];dead=deadmask(w,z['tree_edges'])
    for k in ks:
        H=dead.copy()
        if k-1 not in CODED:H[:,5*k:5*k+5]|=dead[:,5*k-5:5*k]
        t=Dataset(w,k,H);start=time.time()
        for i in range(runs):
            r=find(t,460100+1000*k+i,debug)
            if r:print('sample',k,i,len(r['terms'])+79,[m['products'] for m in r['groups']],round(time.time()-start,2),flush=True)
if __name__=='__main__':test(list(map(int,sys.argv[3:])),int(sys.argv[1]),int(sys.argv[2]))
