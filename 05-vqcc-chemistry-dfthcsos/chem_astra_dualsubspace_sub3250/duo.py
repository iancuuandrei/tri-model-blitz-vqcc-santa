# SPDX-License-Identifier: Apache-2.0
"""Joint contractions on the low axis and adaptive completion on the high axis."""
from triangular import *
from symmetry import symmetry,decode_words
from itertools import chain
def cols_as_int(col):
    return sum(h<<(75*i) for i,h in enumerate(col))
def unpackcol(x):
    return [(x>>(75*i))&U for i in range(15)]
def project_col(x,v):
    y=0
    for i in bits(v):y^=x>>(75*i)
    return y&U
def tog(a):
    y,_,h,_,_=toggle(a)
    return sum((h&U)<<(75*i) for i in bits(y))
def fits(t,sl,V,P,rng,flags,cap,rep=3,debug=0):
    # Every variable has one owner. A flag can mix arbitrary output columns.
    # Column elimination of the constraints also gives a block-triangular
    # null space. A free direction touches only itself and earlier columns.
    H=[[a for a in t.holes[i] if a%16>=3 or not odd(toggle(a)[2]&V)] for i in sl]
    X=[cols_as_int(t.X[t.J[i]]) for i in sl];b=len(X)
    goal=sum(odd(V&t.p[t.J[i]])<<j for j,i in enumerate(sl))
    PP=[cols_as_int(matrix(p))for p in P]
    ph=sum(odd(p[2]&p[3]&V)<<i for i,p in enumerate(P))
    mixed=[];pures=[];variables=[];start=[]
    for j in range(b):
        start.append(len(variables));m=PP+[tog(a)for a in H[j]]
        ph0=ph|sum(odd(toggle(a)[2]&V)<<(i+len(P)) for i,a in enumerate(H[j])if a%16==0)
        variables+=m;mixed.append(m);pures.append(ph0)
    start.append(len(variables))
    # Order pivots by descending column, so null directions are supported
    # on the owning column and subsequent ones.
    base={};null=[[]for j in sl];rhs=0
    for j in reversed(range(b)):
        def syn(x):
            return sum(project_col(x,l)<<(75*r) for r,(l,f) in enumerate(flags) if f>>j&1)
        rhs^=syn(X[j])
        for i in range(start[j],start[j+1]):
            z=add(base,syn(variables[i]),1<<i)
            if z is not None:null[j].append(z)
    init=solve(base,rhs)
    if init is None:return
    if debug:print('low',len(base),list(map(len,null)),flush=True)
    maskcol=[(1<<len(m))-1 for m in mixed]
    def pick(j,a):return (a>>start[j])&maskcol[j]
    def image(j,a):return mul(pick(j,a),mixed[j])
    free=[[image(j,m) for m in ns]for j,ns in enumerate(null)]
    for trial in range(rep):
        assign=init;prefix=[];Y=[];sizes=[]
        for j in range(b):
            x=X[j]^image(j,assign)
            # Map the 75 coefficients into the quotient by the preceding rows.
            K=perp(prefix,75);d=len(K)
            local=[*free[j],x]
            def resid(u):
                return sum(odd(u&r)<<i for i,r in enumerate(K))
            def unit(a):
                q=0
                for i in range(15):
                    q|=resid(a&U)<<(i*d);a>>=75
                return q
            def mix(v):
                return [resid(project_col(a,v)) for a in local]
            dep=0;sel=0;u=[0]*len(local)
            if d:
                known=perp([a for x0 in local for a in transpose(unpackcol(x0))],15) if False else []
                L={}
                for v,f in flags:
                    if f==1<<j:add(L,v,0)
                # Search dependent rows that are cheap modulo the prefix.
                cost=0
                while cost<=len(local)+3 and len(L)<15 and len(K)>75-2*cap:
                    if j==b-1 and 75-d+15-len(L)<=2*cap:break
                    tries=min(48,5+max(0,d+cost-len(local))*3)
                    if cost+d>len(local)+6:break
                    for it in range(tries):
                        v=rng.randint(1,32767)
                        if solve(L,v)!=None:continue
                        test=[a|(z<<cost) for a,z in zip(u,mix(v))]
                        sub=span(test[:-1]);sol=solve(sub,test[-1])
                        if sol is not None:break
                    else:break
                    add(L,v,0);u=test;sel=sol;dep+=1;cost+=d
                nk=kernel(u[:-1])
                sel^=mul(rng.getrandbits(len(nk)),nk)
            assign^=mul(sel,null[j])
            col=unpackcol(x^mul(sel,free[j]))
            Y.append(col);prefix.extend(col);sizes.append(len(span(prefix)))
        rank=sizes[-1]
        if debug:print('ranks',sizes,flush=True)
        if rank>2*cap:continue
        masks=[pick(j,assign)for j in range(b)]
        need=goal^sum(odd(m&p)<<j for j,(m,p) in enumerate(zip(masks,pures)))
        rows=transpose(prefix);rows.append(mul(V&U,rows))
        # Remove full common directions to stay within the native Walsh limit.
        full=perp([r>>(15*j)&32767 for r in rows for j in range(b)],15)
        Q=perp(full,15);n=len(Q)
        if full:
            T=span(Q)
            rows=[sum(solve(T,(v>>(15*j))&32767)<<(n*j) for j in range(b)) for v in rows]
        if n*b-2*cap+(rank<2*cap)>19:continue
        for ts,m,meta in pairs(rows,n,b,V,rng,count=240,dmax=n*b-2*cap):
            if m!=need:continue
            val=[(mul(y,Q),mul(z,Q),a,c,f) for y,z,a,c,f in ts]
            verify_matrix(val,Y,V,need)
            meta.update(indices=sl,products=len(ts),ladder=sizes,flags=flags,nullities=list(map(len,null)))
            return val,masks,H,meta
def ideal(t,ids,V,P,rng,cap,a,e,trials=4,debug=False):
    # a full common contractions. e restrictions on the next low row.
    b=len(ids);sl=sorted(ids,key=lambda i:len(t.holes[i]),reverse=True)
    for it in range(trials):
        basis=[32767]+[rng.randint(1,32766)for _ in range(2)]
        if (it%4==3 or not a and not e) and P:
            basis[0]=contractions(P,[t.holes[i]for i in ids],rng)[it//4]
        flags=[(v,1<<j) for v in basis[:a] for j in range(b)]
        for j in range(e):
            f=1<<j
            if it%3==1:
                f|=rng.getrandbits(b-e)<<e
            if it%3==2:
                f|=rng.getrandbits(b-e)<<e
            flags.append((basis[a],f))
        r=fits(t,sl,V,P,rng,flags,cap,rep=2,debug=debug)
        if r:return r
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
    P=[];edits=[];groups=[]
    for a in range(0,t.b,6):
        sl=idx[a:a+6];hit=None
        test=()
        if a==6:test=((37,0,3),(37,0,2))
        if a==12:test=((34,1,3),(35,1,1),(35,1,0),(35,0,5),(36,0,5))
        if a==18:
            if len(sl)==6:test=((32,1,5),(33,1,4),(34,1,3),(35,1,2))
            else:test=((27,1,4),(28,1,3),(29,1,1),(29,1,0),(30,1,0))
        for cap,n,e in test:
            if debug:print('test',a,cap,n,e,sorted(len(t.holes[j])for j in sl),flush=True)
            hit=ideal(t,sl,V,P,rng,cap,n,e,3,debug>1)
            if hit:break
        if not hit and a>=12 and len(sl)==6:hit=alternate(t,sl,V,P,rng)
        if not hit:
            for z in range(4):
                if z:
                    sub=idx[a:a+8];rng.shuffle(sub);idx[a:a+8]=sub;sl=idx[a:a+6]
                hit=block(t,sl,V,P,rng,a//6)
                if hit:break
        if not hit:return
        combine(P,t,hit,edits,groups)
        if debug:print('solved',a,hit[-1],flush=True)
    return dict(k=t.k,projection=V,seed=seed,groups=groups,terms=P,edits=edits)
def diagnostic(k,n,debug):
    z,m=symmetry('guarded.npz');w=z['angle_words'];dead=deadmask(w,z['tree_edges'])
    if k-1 not in CODED:dead[:,5*k:5*k+5]|=dead[:,5*k-5:5*k]
    t=Dataset(w,k,dead);start=time.time()
    for i in range(n):
        r=trial(t,414235+1000*k+i,debug)
        if r:print('sample',k,i,len(r['terms'])+79,[m['products'] for m in r['groups']],round(time.time()-start,2),flush=True)
if __name__=='__main__':diagnostic(*map(int,sys.argv[1:]))