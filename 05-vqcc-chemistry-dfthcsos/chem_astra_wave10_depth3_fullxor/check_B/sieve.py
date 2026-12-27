# SPDX-License-Identifier: Apache-2.0
"""Search a common low flag and two high subspaces from a masked table."""
from triangular import *
from symmetry import symmetry,decode_words
@lru_cache(None)
def kernel47():
    z=CDLL(str(Path('sieve.dll').resolve())).sieve
    z.argtypes=[c_int,POINTER(c_int),POINTER(c_uint64),c_int,c_int,POINTER(c_uint32),c_uint64,POINTER(c_uint64),POINTER(c_int)]
    return z

def native_fit(t,ids,V,P,rng,cap,a,e,trials,stats):
    b=len(ids)
    H0={i:[x for x in t.holes[i] if x%16>=3 or not odd(toggle(x)[2]&V)] for i in ids}
    sl=sorted(ids,key=lambda i:len(H0[i]),reverse=True)
    sl=sl[:e][::-1]+sl[e:][::-1]
    H=[H0[i] for i in sl];X=[t.X[t.J[i]]for i in sl]
    need=sum(odd(V&t.p[t.J[i]])<<j for j,i in enumerate(sl))
    PP=[matrix(f) for f in P]
    M=[PP+[matrix(toggle(u))for u in holes]+[x] for x,holes in zip(X,H)]
    data=words128([r for m in M for col in m for r in col])
    start=[0]
    for m in M:start.append(start[-1]+len(m))
    offsets=(c_int*(b+1))(*start);out=(c_uint64*(b*6))();log=(c_int*b)()
    perms=contractions(P,H,rng,count=64)
    stat=[cap,a,e,0,0,0,0];stats.append(stat)
    for it in range(trials):
        stat[3]+=1
        vs=[32767 if it%3==0 else perms[(it-1)%64],rng.randint(1,32766),rng.randint(1,32766)]
        if len(span(vs))!=3:continue
        flags=[(v,(1<<b)-1)for v in vs[:a]]
        if e:flags.append((vs[a],(1<<e)-1))
        flagv=(c_uint32*(2*len(flags)))(*(v for f in flags for v in f))
        rank=kernel47()(b,offsets,data,cap,len(flags),flagv,rng.getrandbits(63),out,log)
        if rank<=0:continue
        stat[4]+=1
        if rank==2*cap and (15-a)*b-2*cap-e>=15-a:continue
        masks=[sum(int(out[6*j+i])<<(64*i)for i in range(6)) for j in range(b)]
        Y=[x.copy() for x in X];goal=need
        for j,mask in enumerate(masks):
            for i in bits(mask):
                if i<len(P):goal^=odd(P[i][2]&P[i][3]&V)<<j
                else:
                    addr=H[j][i-len(P)]
                    if addr%16==0:goal^=odd(V&toggle(addr)[2])<<j
                for l,v in enumerate(M[j][i]):Y[j][l]^=v
        Q=perp(vs[:a],15);n=len(Q)
        rows=transpose([v for col in Y for v in col])
        if a:
            T=span(Q)
            rows=[sum(solve(T,(v>>(15*j))&32767)<<(n*j) for j in range(b)) for v in rows]
        rows.append(mul(V&U,rows))
        if n*b-2*cap+(rank<2*cap)>19:continue
        stat[5]+=1
        for ts,m,meta in pairs(rows,n,b,V,rng,count=230,dmax=n*b-2*cap):
            stat[6]+=1
            if goal!=m:continue
            val=[(mul(y,Q),mul(z,Q),h,g,f) for y,z,h,g,f in ts]
            verify_matrix(val,Y,V,goal)
            meta.update(indices=sl,products=len(ts),ladder=list(log),flags=flags,attempt=it)
            return val,masks,H,meta
        if stat[5]>=5:break
def combine(P,t,hit,edits,groups):
    ts,maps,H,meta=hit;groups.append(meta)
    labels=[t.F[j]for j in meta['indices']]
    for j,m in enumerate(maps):
        for i in bits(m):
            if i<len(P):P[i]=(*P[i][:-1],P[i][-1]^labels[j])
            else:edits.append((H[j][i-len(P)],labels[j]))
    P.extend((y,z,h,g,mul(f,labels)) for y,z,h,g,f in ts)
def trial(t,seed,debug=0):
    rng=Random(seed);V=t.parity(rng)
    idx=sorted(range(t.b),key=lambda j:len(t.holes[j])+rng.random())
    P=[];edits=[];groups=[];history=[]
    for a in range(0,t.b,6):
        sl=idx[a:a+6];hit=None;stats=[];history.append(stats)
        test=()
        if a==6:test=((37,0,4),(37,0,3))
        if a==12:test=((35,1,2),(35,1,1),(36,1,0),(36,0,5))
        if a==18:
            if len(sl)==6:test=((33,2,1),(34,2,0),(34,1,5),(34,1,4),(35,1,3),(35,1,2),(36,1,0))
            else:test=((28,1,0),(29,1,0),(29,0,5),(30,1,0),(30,0,4),(30,0,3))
        for cap,n,e in test:
            hit=native_fit(t,sl,V,P,rng,cap,n,e,18,stats)
            if hit:break
        if not hit and a>=12 and len(sl)==6:hit=alternate(t,sl,V,P,rng)
        if not hit:
            for z in range(5):
                if z:
                    sub=idx[a:a+8];rng.shuffle(sub);idx[a:a+8]=sub;sl=idx[a:a+6]
                hit=block(t,sl,V,P,rng,a//6)
                if hit:break
        if debug:print('test',a,[len(t.holes[i])for i in sl],stats,flush=True)
        if not hit:return
        combine(P,t,hit,edits,groups)
        if debug:print('solved',a,hit[-1],flush=True)
    return dict(k=t.k,projection=V,seed=seed,groups=groups,terms=P,edits=edits,history=history)
def diagnostic(ks,n,debug):
    z,m=symmetry('guarded.npz');w=z['angle_words'];dead=deadmask(w,z['tree_edges'])
    for k in ks:
        H=dead.copy()
        if k-1 not in CODED:H[:,5*k:5*k+5]|=dead[:,5*k-5:5*k]
        t=Dataset(w,k,H);start=time.time()
        for i in range(n):
            r=trial(t,414235+1000*k+i,debug)
            if r:print('sample',k,i,len(r['terms'])+79,[m['products'] for m in r['groups']],round(time.time()-start,2),flush=True)
if __name__=='__main__':diagnostic(list(map(int,sys.argv[3:])),int(sys.argv[1]),int(sys.argv[2]))