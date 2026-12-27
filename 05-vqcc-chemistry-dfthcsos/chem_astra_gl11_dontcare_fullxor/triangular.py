# SPDX-License-Identifier: Apache-2.0
"""Conditional rank minimization over a changing high-space quotient.
One new column may collapse into any span of *earlier* residual matrices.
Every trial checks the lift back to 1219 independent constraints."""
from stratified import *
def fold(t,sl,V,P,rng,force=(),cap=31,debug=False,extra=(),nfirst=0):
    H=[[a for a in t.holes[i] if a%16>=3 or not odd(toggle(a)[2]&V)] for i in sl]
    X=[t.X[t.J[i]] for i in sl]
    b=len(sl)
    need=sum(odd(V&t.p[t.J[i]])<<j for j,i in enumerate(sl))
    prefix=[];Y=[];masks=[];sizes=[]
    for j in range(b):
        Z=perp(prefix,75); d=len(Z)
        M=P+[toggle(a) for a in H[j]]
        def high(x):return sum(odd(z&x)<<i for i,z in enumerate(Z))
        def contract(v):
            # Map an extra low contraction into the high quotient.
            return [high(odd(y&v)*h ^ odd(z&v)*g) for y,z,h,g,_ in M]+[high(mul(v,X[j]))]
        S={};u=[];pen=0
        # First constrain all common low directions (not projected).
        current=tuple(force)+(tuple(extra) if j<nfirst else ())
        for v in current:
            constraints=[(odd(y&v)*h ^ odd(z&v)*g)&U for y,z,h,g,_ in M]+[mul(v,X[j])]
            if u:u=[a|(b1<<pen) for a,b1 in zip(u,constraints)]
            else:u=constraints
            pen+=75
        if u:
            S=span(u[:-1]);mask=solve(S,u[-1])
            if mask is None:return
        else:u=[0]*(len(M)+1);mask=0
        keep=0
        if d:
            # One dependent low combination costs d equations instead of 75.
            # Annihilators selected here are local to this output.
            probes=min(15-len(current),max(0,(len(M)-pen+2)//d))
            if j==b-1:probes=min(probes,max(0,75-d+15-len(current)-2*cap))
            C=span(current)
            for _ in range(probes):
                for it in range(6):
                    v=rng.randint(1,32767)
                    if solve(C,v)!=None:continue
                    a=[x|(y<<pen) for x,y in zip(u,contract(v))]
                    L=span(a[:-1])
                    hit=solve(L,a[-1])
                    if hit!=None:break
                else:break
                mask=hit;S=L;pen+=d;u=a;add(C,v,0);keep+=1
        if pen:
            R=kernel(u[:-1]);mask^=mul(rng.getrandbits(len(R)),R)
        y=X[j].copy()
        for i in bits(mask):
            p=M[i]
            if i<len(P):need^=odd(p[2]&p[3]&V)<<j
            elif H[j][i-len(P)]%16==0:need^=odd(V&p[2])<<j
            for l in bits(p[0]):y[l]^=p[2]&U
            for l in bits(p[1]):y[l]^=p[3]&U
        Y.append(y);prefix.extend(y);masks.append(mask)
        sizes.append([d,len(M),keep,len(span(prefix))])
    Q=perp(force,15);T=span(Q);n=len(Q)
    rows=transpose(prefix)
    if force:
        rows=[sum(solve(T,(v>>(15*j))&32767)<<(n*j) for j in range(b)) for v in rows]
    if debug:print('rank',sizes,'paid',len(span(rows)),flush=True)
    if len(span(rows))>2*cap:return
    rows.append(mul(V&U,rows))
    for ts,m,meta in pairs(rows,n,b,V,rng,count=220,dmax=n*b-2*cap):
        if m!=need:continue
        val=[(mul(y,Q),mul(z,Q),a,c,f) for y,z,a,c,f in ts]
        verify_matrix(val,Y,V,need)
        meta.update(indices=sl,products=len(ts),ladder=sizes,low=list(force))
        return val,masks,H,meta
def optimize_trial(t,seed,debug=False):
    rng=Random(seed);V=t.parity(rng)
    idx=sorted(range(t.b),key=lambda j:len(t.holes[j])+rng.random())
    # Reserve one flexible column for the third block, then distribute
    # the remaining adjustable directions in order of contraction cost.
    tail=idx[12:]
    if t.b==23:
        rest=tail[-2:]
        body=tail[:-2];rng.shuffle(body)
        idx[12:]=body[-5:]+[rest[0]]+body[:-5]+[rest[1]]
    else:idx[12:]=tail[4:10]+tail[:4]+tail[10:]
    P=[];edits=[];groups=[]
    for a in range(0,t.b,6):
        sl=idx[a:a+6];hit=None
        if a<12:
            for z in range(8):
                stop=12 if z<3 else 15
                sub=idx[a:stop];rng.shuffle(sub);idx[a:stop]=sub;sl=idx[a:a+6]
                hit=block(t,sl,V,P,rng,0)
                if hit:break
        else:
            if len(sl)==5:
                order=sorted(sl,key=lambda i:len(t.holes[i]))
                for nfirst in [3,3,4,0,0]:
                    hit=fold(t,order,V,P,rng,cap=30 if nfirst else 31,debug=debug,extra=(32767,),nfirst=nfirst)
                    if hit:break
                if not hit:hit=compact(t,sl,V,P,rng,limit=12000)
            else:
                if a>=18:
                    order=sorted(sl,key=lambda i:len(t.holes[i]),reverse=True)
                    if len(t.holes[order[2]])+len(P)>=152:
                        for attempt in range(5):
                            sx=rng.randint(1,32766)
                            u=order[:3]+order[3:][::-1]
                            hit=fold(t,u,V,P,rng,force=(32767,),cap=35,debug=debug,extra=(sx,),nfirst=3)
                            if hit:break
                if not hit and a>=18 and min(len(t.holes[j])for j in sl)>48:
                    order=sorted(sl,key=lambda i:len(t.holes[i]))
                    for _ in range(3):
                        sx=rng.randint(1,32766)
                        hit=fold(t,order,V,P,rng,force=(32767,sx),cap=34,debug=debug)
                        if hit:break
                if not hit:hit=alternate(t,sl,V,P,rng)
            if not hit:hit=block(t,sl,V,P,rng,a//6)
        if not hit:return
        ts,maps,H,meta=hit;groups.append(meta)
        labels=[t.F[j]for j in meta['indices']]
        for j,m in enumerate(maps):
            for i in bits(m):
                if i<len(P):P[i]=(*P[i][:-1],P[i][-1]^labels[j])
                else:edits.append((H[j][i-len(P)],labels[j]))
        P.extend((y,z,h,g,mul(f,labels)) for y,z,h,g,f in ts)
    return dict(k=t.k,projection=V,seed=seed,groups=groups,terms=P,edits=edits)
if __name__=='__main__':
    d=np.load('guarded.npz');w=d['angle_words'];dead=deadmask(w,d['tree_edges'])
    for k in map(int,sys.argv[1:]):
        t=Dataset(w,k,dead)
        for rep in range(3):
            r=optimize_trial(t,77143+200*k+rep,True)
            if r:print(k,[x['products'] for x in r['groups']],flush=True)
