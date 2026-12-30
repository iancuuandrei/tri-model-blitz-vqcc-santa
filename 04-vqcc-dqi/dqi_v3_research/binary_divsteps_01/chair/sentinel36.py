# SPDX-License-Identifier: Apache-2.0
"""Bijection for a local double-node chart on any affine pair of value and
derivative. No external bit is needed in the encoded value. Decoding the
exceptional branch is a nonlinear recomputation, priced separately."""
from pairs36 import generator
from archive36 import *
from dual36 import np,P,coordinate36
km=P.kmul;ki=P.kinv0;add=P.kadd;sc=P.kscale
def cond(bit,x,y):return tuple(np.where(bit,a,b) for a,b in zip(x,y))
def exchange(bit,x,y):return cond(bit,y,x),cond(bit,x,y)
def empty(x):return (x[0]|x[1])==0
def eq(x,y):
    assert np.array_equal(x[0],y[0]) and np.array_equal(x[1],y[1])
def check(f,S):
    status,D,N,heads,flags,seed,stats=f(S,first_test=1)
    ix=[i for i,x in enumerate(status) if not x];data=S[:,ix];H=heads[:,:,ix]
    tb=P.build_76_tables()
    Y=P.lin_vec(tb['mat_Y'],data);V=P.lin_vec(tb['mat_Yp'],data)
    t=tb['t_of'];ks=tb['kap'];size=len(ix)
    z=np.zeros(size,np.int32);zero=(z,z);one=(np.ones_like(z),z)
    out=np.zeros_like(H)
    out[0]=H[0]
    calc=out.copy()
    recovered={}
    seen=Counter()
    for i in range(1,17):
        b=2*i-1
        raw=Y[i];wp=V[i]
        n,d=raw,one
        a,c=one,zero
        hist=[]
        for j in range(b):
            h=j//2+j%2
            k=ks[i]^ks[h];iv=P.sinv(k)
            if j%2:
                n,d=exchange(recovered[j],n,d)
                a,c=exchange(recovered[j],a,c)
            # P and H of earlier pairs have already been decoded.
            p=calc[j,0]^P.mul(t[i],calc[j,1]),calc[j,1]
            n1=sc(add(d,km(p,n)),iv)
            a1=sc(add(c,km(p,a)),iv)
            wp=sc(add(wp,add(sc(P.ksq(n),p[1]),km(n1,n))),iv)
            n,d=n1,n;a,c=a1,a
            if j and not j%2:
                n,d=exchange(recovered[j-1],n,d)
                a,c=exchange(recovered[j-1],a,c)
            hist.append((j,p,k))
        bit=empty(n);assert np.array_equal(bit,flags[b][ix])
        assert not np.any(bit&empty(a))
        s=cond(bit,d,n);assert not empty(s).any()
        p=km(d,ki(n))
        h=ki(add(km(wp,ki(P.ksq(s))),(p[1],z)))
        # p is in the common extension basis; the stored head is in
        # coefficient coordinates. At a pole store the missing value c/a.
        encoded=cond(bit,km(c,ki(a)),p)
        out[b,0]=encoded[0]^P.mul(t[i],encoded[1]);out[b,1]=encoded[1]
        out[b+1,0]=h[0]^P.mul(t[i],h[1]);out[b+1,1]=h[1]
        # Independent inverse. Obtain the second matrix column by advancing
        # the affine origin. The first column a,c used above started at 1,0.
        l,u=zero,one
        for j,r,k in hist:
            if j%2:l,u=exchange(recovered[j],l,u)
            l,u=sc(add(u,km(r,l)),P.sinv(k)),l
            if j and not j%2:l,u=exchange(recovered[j-1],l,u)
        assert not empty(add(km(a,u),km(c,l))).any()
        pstar=out[b,0]^P.mul(t[i],out[b,1]),out[b,1]
        den=add(km(a,pstar),c)
        y=cond(empty(den),km(l,ki(a)),km(add(u,km(pstar,l)),ki(den)))
        g=empty(den)
        assert np.array_equal(bit,g)
        eq(y,raw)
        n=add(km(a,y),l);d=add(km(c,y),u)
        r=cond(g,zero,pstar)
        h=out[b+1,0]^P.mul(t[i],out[b+1,1]),out[b+1,1]
        w=km(add(ki(h),(r[1],z)),P.ksq(cond(g,d,n)))
        for j,q,k in reversed(hist):
            if j and not j%2:n,d=exchange(recovered[j-1],n,d)
            w=add(sc(w,k),add(sc(P.ksq(d),q[1]),km(n,d)))
            n,d=d,add(sc(n,k),km(q,d))
            if j%2:n,d=exchange(recovered[j],n,d)
        eq(n,raw);eq(d,one);eq(w,V[i])
        recovered[b]=g
        calc[b,0]=r[0]^P.mul(t[i],r[1]);calc[b,1]=r[1]
        calc[b+1]=out[b+1]
        eq(calc[b],H[b]);eq(calc[b+1],H[b+1])
        seen.update(rows=size,orientation=int(bit.sum()),active=int((g&~empty(h)).sum()),
                    regular_zero=int((~g&empty(r)).sum()),no_finite_pole=int(empty(a).sum()),
                    H_zero=int(empty(h).sum()),zero_code=int(empty(pstar).sum()))
    assert np.array_equal(H,calc)
    return seen,out
def run():
    tape=np.load(LAB/'free_width_arch_06/tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    top=1024 if '--fast' in sys.argv else 102400
    collisions=read(ROOT/'receipts/collision36.json')['VERIFIED']['all_words']['examples']
    col=np.array([r['moments']for r in collisions],np.int32)
    forced=np.array([r['syndromes']for r in read(ROOT/'receipts/forced36.json')['VERIFIED']['witnesses']],np.int32)
    raw=[]
    for name in ('008850d0c956-engine-2','008850d0c956-engine-4','e1dee6e5f471-engine-1'):
        for r in read(ROOT/'tmp'/('diagnose-'+name+'.json')):raw.append(r['sample']['shifted'])
    cases=np.array(raw,np.int32)
    f=generator()
    tr=np.array([coordinate36.phi(i,9)for i in range(4096)],dtype=np.int32)
    totals=Counter();report={};witness=None
    for name,data in [('pair',col),('observed',cases),('forced',forced),('controls',tape[102400:102414,:70]),('directed',tape[102414:,:70]),('weighted',tape[:top,:70])]:
        group=Counter();dig=hashlib.sha256()
        for start in range(0,len(data),2048):
            S=data[start:start+2048].T.astype(np.int32)
            if name=='weighted':S=tr[S]
            counts,out=check(f,S);group.update(counts)
            if name=='pair':
                witness=out[:3].transpose(2,0,1).tolist()
                assert witness[0][1]!=witness[1][1]
            dig.update(out.transpose(2,0,1).astype('<u2').tobytes())
        group['tested']=group['rows']//16
        totals.update(group)
        report[name]=dict(**group,seen=len(data),encoded_digest=dig.hexdigest())
        print('VERIFIED',name,group,flush=True)
    return dict(observed=report,total=totals,first_pair=witness,source=sha(Path(__file__)))
if __name__=='__main__':
    data=run()
    save('sentinel36',data,scope='Word bijection at first pivots, derivative included. A program must still generate the sentinel, test it coherently and restore the carry and the HMR phases. No circuit cost or net saving.')
