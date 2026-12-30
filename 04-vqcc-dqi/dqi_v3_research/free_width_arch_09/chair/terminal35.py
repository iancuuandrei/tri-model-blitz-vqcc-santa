# SPDX-License-Identifier: Apache-2.0
"""A fixed 17-coefficient simultaneous solve and a single triangular exit.
All support lengths 0..35 including the multiple padding root at zero.
Neither scalar c=2 quotients nor a DQI binary are required at this boundary.
"""
from double35 import *
import rot35 as rot
from projective import S as sqrt_table

def strip(x,s,back):
    # This is a permutation on each register. Omitted positions are known zero.
    y=np.zeros_like(x)
    for k,i in groups(s):
        if k:
            assert not (x[-k:,i] if back else x[:k,i]).any()
            y[:,i]=np.roll(x[:,i],k if back else -k,axis=0)
        else:y[:,i]=x[:,i]
    return y
def inputs(d):
    assert d.shape[0]==36 and d[-1].all()
    a=sqrt_table[d[::2]];b=sqrt_table[d[1::2]]
    s=np.minimum(first(a),first(b))
    eq(s,first(d)//2)
    assert (s<=17).all()
    v=strip(a,s,False)
    eta=v[0]==0
    v^=np.where(eta,strip(b,s,False),0)
    assert v[0].all()
    return a,b,s,v,eta

def triangle(a,b):
    # 1+X theta(X^2), theta=rev17 A/rev17 B mod z^17.
    theta=ag.solve(a[::-1],b[::-1],17)
    f=blank(35,a.shape[1]);f[0]=1;f[1::2]=theta
    return f
def forward(d,p,stats):
    a,b,s,v,eta=inputs(d)
    u=sqrt_table[p[::2]];w=sqrt_table[p[1::2]]
    # Both right-hand sides use the same (always regular) v reduced modulo b.
    r=inv(b,rem(v,b))
    test=rem(prod(v,r),b)
    assert (test[0]==1).all() and not test[1:].any()
    alpha=strip(rem(prod(u,r),b),s,False)
    beta=strip(rem(prod(w,r),b),s,False)
    t=mul(u[17],I[b[17]])
    h=blank(35,d.shape[1]);h[-1]=t
    h[:34:2]=beta[::-1];h[1:34:2]=alpha[::-1]
    out=sq(series(triangle(a,b),h,35)[::-1])
    q=blank(34,d.shape[1]);q[::2]=sq(alpha);q[1::2]=sq(beta)
    lhs=prod(lift(sq(b)),out)
    lhs^=prod(d,q);eq(lhs[:35],p);assert not lhs[35:].any()
    stats['lifted']+=pop(s>0);stats['eta']+=pop(eta)
    stats['eta_lifted']+=pop(eta&(s>0))
    stats['constant_zero_after_shift_in_B']+=pop(strip(b,s,False)[0]==0)
    stats['max_shift']=max(stats['max_shift'],int(s.max()))
    return out,h
def backward(d,y):
    # The inverse knows only the physical rows d,y. No alpha/beta, m, s or
    # flags are returned by forward. Two product additions reconstruct p.
    a,b,s,v,eta=inputs(d)
    h=ag.solve(sqrt_table[y[::-1]],triangle(a,b),35)
    alpha=h[1:34:2][::-1];beta=h[:34:2][::-1];t=h[-1]
    u=rem(prod(v,strip(alpha,s,True)),b)
    w=rem(prod(v,strip(beta,s,True)),b)
    z=blank(35,d.shape[1]);z[1::2]=sq(w)
    z[::2]=sq(plus(u,mul(b,t)))
    return z

def reference(t):
    A,B,m,ok,j=normal(t)
    aug,mm=rot.reverse_blocks(t);eq(mm,m)
    X,P,k,ok2,j=normal(aug);eq(X,A);eq(m,k);eq(ok,ok2)
    d=A[::-1];p=P[::-1]
    return d,p,B,m,ok
def check_support(d,p,y,b,m):
    out=blank(71,len(m))
    for k,ix in groups(m):
        h=35-k
        assert not d[:h,ix].any() and not p[:h,ix].any()
        D=d[h:,ix]
        assert D[0].all() and D[-1].all()
        out[:k+1,ix]=mul(D,I[D[0]])
        if k:
            old=psi(D,b[:k,ix][::-1])
            eq(rem(y[:,ix],D),old)
            out[36:36+k,ix]=old
        else:assert not y[:,ix].any()
    return out
def main():
    check7();quick='--fast' in sys.argv
    data={};pos0=0
    if not quick:
        location=R9/'tmp'/'terminal35-u16.bin'
        loc_p=R9/'tmp'/'terminal35-P.bin'
        buf_p=np.memmap(loc_p,dtype='<u2',mode='w+',shape=(103078,35))
        buf=np.memmap(location,dtype='<u2',mode='w+',shape=(103078,106))
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if quick and name=='weighted':src=src[-256:]
        hh=Hs('normalized_terminal','padded_DP','D_K','all_D_K','moments')
        stats=Counter();deg=Counter();n=0
        for pos,z in pieces(src,2048):
            t,m=paired(z[:70],Counter());d,p,b,m2,ok=reference(t);eq(m,m2)
            n+=pop(ok);deg.update(map(int,m))
            y,h=forward(d,p,stats)
            recovered=backward(d.copy(),y.copy());eq(recovered,p)
            out=check_support(d,p,y,b,m)
            if not quick:
                buf[pos0:pos0+len(m)]=np.vstack((d,h,y)).T
                buf_p[pos0:pos0+len(m)]=p.T
                pos0+=len(m)
            for k,ix in groups(m):
                q=35-k
                if k:eq(series(d[q:,ix][::-1],z[:70,ix],70),cut(recovered[q:,ix][::-1],70))
                else:assert not z[:70,ix].any()
            for u,val in zip(hh.values(),(out,np.vstack((d[:,ok],p[:,ok])),np.vstack((d[:,ok],y[:,ok])),np.vstack((d,y)),z[:70])):
                u.update(canonical_bytes(val))
        hashes=hexes(hh)
        if not quick:
            old=read(R9/'receipts'/'double35.json')['VERIFIED']['cohorts'][name]
            for k in ('normalized_terminal','moments'):assert hashes[k]==old['hashes'][k]
            assert n==old['supported']
        print('VERIFIED',name,len(src),n,dict(stats),hashes['padded_DP'],flush=True)
        data[name]=dict(rows=len(src),linked=n,stats=dict(stats),support=dict(deg),hashes=hashes,failed=0)
    if quick:return
    assert pos0==103078
    buf_p.flush();del buf_p
    buf.flush();del buf
    finish9('terminal35',dict(cohorts=data,fixture_sha256=digest(location),P_sha256=digest(loc_p),word_shape=[36,35],orders=17,number_of_rhs=2,
        scope='Exact word transform from padded D,P to weighted K, compared with the true support for all degrees. Same fixed order for both right-hand sides.'),
        dict(missing=['gate realization of the two RHS division and triangular map','coherent shifts and phase','tape preparation and longer gaps','scan and global accounting'],
             full_T=None,full_Q=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
