# SPDX-License-Identifier: Apache-2.0
"""Dual public correction and a masked Frobenius product in one field scalar.
All data sets and coefficient schedules are fixed, including negative tests.
No root oracle inside the projected evaluation."""
from domain35 import *
L=4027
def opened(lam):
    # Effective mask lambda.  Reduce U lambda mod x^4095+1, then retain
    # exponents 2..4026 in the quotient.  Low 70 coefficients belong to S.
    u=np.array(P.build_76_tables()['U'],dtype=F.Z)
    assert len(u)==69 and u[-1]==1 and not u[:2].any()
    f=prod(u[:,None],lam[:,None])[:,0]
    f[:len(f)-4095]^=f[4095:];f=f[:4095]
    r=zeros(L,1)[:,0]
    for j in reversed(range(2,L)):
        r[j]=f[j+68]
        f[j:j+69]^=mul(u,r[j])
    assert not f[70:].any()
    return f[:70],r
def active(r,h):
    n=len(r)
    a=min(35*h,n);b=(n-1)//h+1
    idx=np.arange(a)[:,None]+h*np.arange(b)
    return np.where(idx<n,r[idx%n],0).astype(F.Z)
def frob(x,t):
    for _ in range(t):x=sq[x]
    return x
def jet(n,d,horizon,steps):
    for t in range(steps):
        h=1<<t
        k=min(horizon,len(n)+35*h)
        z=zeros(k,n.shape[1])
        factor=frob(d,t)
        for i in range(0,min(36,(k-1)//h+1)):
            a=min(len(n),k-i*h)
            z[i*h:i*h+a]^=mul(n[:a],factor[i])
        n=z
    return n
def linear(m,x):
    # Cap temporary storage on tall, short and square H matrices.
    y=zeros(len(m),x.shape[1])
    for i in range(0,len(m),32):
        for j in range(0,x.shape[1],16):
            y[i:i+32,j:j+16]=np.bitwise_xor.reduce(mul(m[i:i+32,:,None],x[None,:,j:j+16]),axis=1)
    return y
def split_dot(d,n,t,r,flip=False):
    # One global contraction. No S, positions, amplitudes, K or root tests.
    assert 0<=t<=12 and d[-1].all()
    u=d[::-1];v=n[::-1]
    h=1<<t;A=jet(v,u,len(r),t)
    m=active(r,h)
    B=frob(jet(np.ones_like(v[:1]),u,m.shape[1],12-t),t)
    assert (len(A),len(B))==m.shape
    c=np.bitwise_xor.reduce(mul(A,linear(m,B)),axis=0)
    return c if flip else mul(c,iv[u[0]])
def phase_check(fast):
    mask,lam,probe,wu=masks()
    p,r=opened(mask)
    r_eval=eval_poly(r,np.arange(4096,dtype=F.Z))
    eq(mul(np.arange(4096,dtype=F.Z),eval_poly(p,np.arange(4096,dtype=F.Z)))^mul(wu,r_eval),probe)
    tests=Counter();hist=Counter()
    dd=[];nn=[];target=[];input_sha=hashlib.sha256()
    for pos,k,x,e,S in arrays(fast):
        actual=np.bitwise_xor.reduce(mul(probe[x],e),axis=0)
        left=np.bitwise_xor.reduce(mul(p[:,None],S.T),axis=0)
        rhs=np.bitwise_xor.reduce(mul(mul(wu[x],r_eval[x]),e),axis=0)
        eq(actual,left^rhs)
        tests['weighted']+=len(actual);tests['root_count']+=x.size
        tests['lost_without_opening']+=int((left!=0).sum())
        input_sha.update(canon(actual))
        if k not in hist:
            take=1 if fast else 5
            z,d,n,_,_=P.run_76_batch(S[:take].T.astype(np.int32))
            assert not any(z)
            dd.append(d);nn.append(n);target.append(rhs[:take])
        hist[k]+=len(actual)
    d=np.hstack(dd).astype(F.Z);n=np.hstack(nn).astype(F.Z);y=np.hstack(target)
    tests['split_rows_per_cut']=len(y)
    if not fast:assert input_sha.hexdigest()==read(HERE35/'receipts/domain.json')['VERIFIED']['dot_sha']
    for t in range(13):
        v=split_dot(d,n,t,r)
        eq(v,y)
        tests['split_dots']+=len(y)
        if t==3:
            broken=split_dot(d,n,t,r,True)
            tests['lost_without_scale']=int((broken!=y).sum())
            assert tests['lost_without_scale']
        if not t%4:print('VERIFIED',t,len(y),flush=True)
    tests['mismatches']=0
    return dict(checks=tests,opening_sha=sha(p),effective_sha=sha(r),field_result_sha=input_sha.hexdigest(),
                target_sha=sha(y),first=2,last=4026,remaining_field_coefficients=L-2,opening_coefficients=70)
if __name__=='__main__':
    data=phase_check('--fast' in sys.argv)
    print('VERIFIED',data)
    result('opening',data,dict(scope='Public correction on all weighted rows. Same mask in 13 factorizations on a stratified subset. Word checks, no gate claims.'))
