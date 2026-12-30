# SPDX-License-Identifier: Apache-2.0
"""All odd jumps on a q-adic tape. First column in both directions. The
word oracle handles longer blocks; the physical clocks currently require e=0.
"""
from placed import *
from direct import seq as moments

def unpack(grid):
    # q-adic columns -> ordinary X polynomial. The two highest registers
    # already have the correct monomial coefficients after every shear.
    a=grid.copy()
    for lo in range(2*(len(a)//2-1),-1,-2):
        for i in range(lo+2,len(a)):
            a[i-1]^=a[i]
            a[i-2]^=mul(2048,a[i])
    return a

@cache
def assembly(n):
    return unpack(np.eye(n,dtype=np.int32))

def decode(grid):
    if len(grid)<=2:return grid.copy()
    return br.change(assembly(len(grid)),grid)

def inverse_unit(grid,length):
    assert grid[:2].any(axis=0).all()
    if length==1:return mp.reciprocal(grid[:2])
    raw=decode(grid[:2*length])
    jet=br.change(br.basis('jet',2*length,length),raw).reshape(length,2,-1)
    inv=br.reciprocal(jet,None,None)
    return br.change(br.inverse_basis('jet',2*length,length),inv.reshape(2*length,-1))

def step(p,w,e):
    n=p.shape[1];L=len(p)//2;h=2*e+1
    assert h<=L
    d=inverse_unit(p[2*e:],e+1)
    if e==0:
        u=p.reshape(L,2,n).transpose(1,0,2)
        b=sq(d[1])
        a=np.vstack((sq(d[0])^mul(b,2048),b))
        inc=ext(a[:,None,:],u[:,1:])
        inc[0]^=mul(b,u[0,:-1]^u[1,:-1]);inc[1]^=mul(b,u[1,:-1])
        return d,inc.transpose(1,0,2).reshape(2*(L-1),n)^w[:2*(L-1)]
    dd=blank(2*h+1,n);dd[::2]=sq(d)
    top=br.prod(decode(p),dd)
    top[:2*h]^=br.timesq(d,e)
    v=br.splitq(top,L)
    assert not v[:2*h].any()
    return br.splitq(d,e+1),v[2*h:2*L]^w[:2*(L-h)]

def all_digits(raw):
    n=raw.shape[1]
    # The word experiment retains two residuals. Their storage is NOT a
    # measured reversible input stage.
    p=br.change(initial(),raw);w=blank(70,n)
    out=blank(70,n);cursor=np.zeros(n,np.int32);hist=Counter()
    for j in range(35):
        taken=np.flatnonzero(cursor==j)
        if not len(taken):continue
        L=35-j
        for e,loc in groups(first(p[:2*L,taken])//2):
            if e==L:continue
            k=taken[loc];h=2*e+1
            q=p[:2*L,k];r=w[:2*L,k]
            digit,low=step(q,r,e)
            out[2*(j+e):2*(j+h),k]=digit
            p[:2*(L-h),k]=low;w[:2*(L-h),k]=q[:2*(L-h)]
            cursor[k]+=h;hist[h]+=len(k)
    return out,hist,cursor

def marks(t):
    n=t.shape[1];hops=blank(35,n);idx=np.zeros(n,np.int32)
    for j in range(35):
        k=np.flatnonzero(idx==j)
        if not len(k):continue
        l=first(t[2*j:,k])//2
        live=l<35-j
        e=l[live];c=k[live]
        end=j+2*e
        assert (end<35).all()
        hops[end,c]=e+1
        idx[c]=end+1
    return hops,idx

def reverse_order(t):
    ends,m=marks(t);n=t.shape[1]
    D=blank(36,n);A=blank(35,n)
    D[35-m,np.arange(n)]=1
    for j in range(34,-1,-1):
        for count,i in groups(ends[j]):
            if not count:continue
            e=count-1;h=2*e+1;r=34-j
            digit=t[2*(j-e):2*(j+1),i]
            d=decode(digit)
            f=D[:r+1,i];g=A[:r,i]
            v=br.prod(f,d)^br.timesq(g,e+1)
            u=br.timesq(f,e).copy()
            D[:r+h+1,i]=v;A[:r+h,i]=u
    assert D[-1].all() and eval_q(D).any(axis=0).all()
    return D,A,m

def divide_q(v,e):
    if not e:return v.copy()
    out=br.splitq(v,e);assert not out[:2*e].any()
    return out[2*e:]

def strip(D,A):
    # No tape, order or degree information enters this direction.
    D=D.copy();A=A.copy();n=len(D[0])
    out=blank(70,n);used=np.zeros(n,np.int32)
    for j in range(35):
        k=np.flatnonzero(used==j)
        if not len(k):continue
        m=35-j
        g=br.splitq(A[:m,k],m//2)
        for v,loc in groups(first(g)):
            i=k[loc]
            if v==m:
                assert not D[:m,i].any() and (D[m,i]==1).all()
                continue
            e=v//2;h=2*e+1;assert h<=m
            F=divide_q(A[:m,i],e)
            l=e+1
            if e==0:
                u=eval_q(F);w=eval_q(D[:m+1,i])
                d=ext(mp.reciprocal(u),w)
            else:
                x=blank(max(len(F),2*l),len(i));x[:len(F)]=F
                y=inverse_unit(br.splitq(x,l),l)
                z=br.prod(y,D[:m+1,i])
                d=decode(br.splitq(z,l)[:2*l])
            G=divide_q(D[:m+1,i]^br.prod(F,d),l)
            out[2*(j+e):2*(j+h),i]=br.splitq(d,l)
            D[:m-h+1,i]=F;A[:m-h,i]=G
            used[i]+=h
    return out,used

def evaluate(name,data,reference=None):
    counts=Counter();hist=Counter();hh=Hs('raw','tape','DA','restored','simple')
    for s in range(0,len(data),2048):
        batch=data[s:s+2048]
        raw=batch[:,:70].T.astype(np.int32)
        tape,spans,m=all_digits(raw)
        hist.update(spans)
        t,good=extraction(raw);eq(tape[:,good],t[:,good])
        d,a,n=reverse_order(tape);eq(m,n)
        if good.any():
            f0,g0=synth_word(tape[:,good]);eq(d[:,good],f0);eq(a[:,good],g0)
        t2,l=strip(d,a);eq(t2,tape);eq(l,m)
        back=recover(d,a);eq(back,raw)
        if reference is not None:
            rows,p=reference
            dd=rows[s:s+len(batch),:36].T.astype(np.int32)
            lam=mul(d[-1],I[dd[-1]]);eq(d,mul(dd,lam))
            pp=mul(p[s:s+len(batch)].T,lam)
            H=br.change(hmatrix(),raw)
            num=br.timesq(pp,35)^prod(H,d)
            assert not num[35:].any()
            eq(num[:35],a)
        counts['rows']+=len(m);counts['extended']+=pop(~good);counts['total_degree']+=int(m.sum())
        for h,z in zip(hh.values(),(raw,tape,np.vstack((d,a)),back,tape[:,good])):h.update(canonical_bytes(z))
    print('VERIFIED',name,dict(counts),dict(hist),flush=True)
    return dict(counts=dict(counts),histogram={str(k):v for k,v in sorted(hist.items())},hashes=hexes(hh))

def special():
    # m=1..35, both ends, all feasible odd jumps. Same independent roots
    # and public moment prescription as study 12 max_bridge.synthetic.
    samples=[]
    for m in range(1,36):
        roots=np.arange(1,m+1,dtype=np.int32)
        p=np.array([k for e in range((m+1)//2) for k in (35-e,36-m+e)],np.int32)
        v=blank(m,len(p))
        for i,r in enumerate(roots):
            den=1
            for z in np.delete(roots,i):den=M.mul(int(den),int(z^r))
            q=int(sq(r)^r^2048)
            power=[1]
            for _ in range(35):power.append(M.mul(q,power[-1]))
            v[i]=I[mul(mul(den,int(r)),np.array(power,np.int32)[p])]
        samples.append(moments(np.tile(roots[:,None],(1,len(p))),v).T)
    return np.vstack(samples)

def main():
    check7();quick='--fast' in sys.argv
    rows,p=dw.data()
    start=0;ans={}
    for name in ('historical','directed','weighted'):
        actual=data6()[COHORTS[name]]
        sl=slice(start,start+len(actual));start+=len(actual)
        if quick and name=='weighted':actual=actual[-128:]
        sl=slice(sl.start,sl.start+len(actual)) if not (quick and name=='weighted') else slice(sl.stop-len(actual),sl.stop)
        ans[name]=evaluate(name,actual,(rows[sl],p[sl]))
    ans['synthetic']=evaluate('synthetic',special())
    assert set(map(int,ans['synthetic']['histogram']))==set(range(1,36,2))
    if quick:return
    q=read(ROOT13/'receipts'/'distribution.json')['VERIFIED']
    fresh=np.vstack([moments(np.array(r['roots'],np.int32)[:,None],np.array(r['amplitudes'],np.int32)[:,None]).T for r in q['examples']])
    ans['missed_draws']=evaluate('missed_draws',fresh)
    assert ans['missed_draws']['counts']['extended']==len(q['examples'])==6
    base=read(ROOT13/'receipts'/'placed.json')['VERIFIED']['cohorts']
    for name in base:assert ans[name]['hashes']['simple']==base[name]['hashes']['tape']
    finish13('odd',dict(cohorts=ans,scope='Word all-odd q-tape forward and inverse without a supplied stop. No charge for these references is credited to the gate circuit.'),
        dict(build=False,new_score=None,net_saving=None,missing=['reversible controlled clocks for nonunit cases','raw input gates and global qualification']))
if __name__=='__main__':main()
