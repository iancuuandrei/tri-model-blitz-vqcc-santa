# SPDX-License-Identifier: Apache-2.0
"""Single interpolation in the forward direction, with inverse-side HMR settlement."""
from fixed13 import *
from functools import cache

@cache
def table(n):
    from numpy import eye,arange,hstack,zeros_like
    # Inverse of [k^i]_(i,k), checked in the production field.
    x=arange(n,dtype=np.int32)
    Mtx=blank(n,n);Mtx[0]=1
    for i in range(1,n):Mtx[i]=mul(Mtx[i-1],x)
    u=hstack([Mtx,eye(n,dtype=np.int32)])
    for i in range(n):
        pos=i+int(np.flatnonzero(u[i:,i])[0])
        u[[i,pos]]=u[[pos,i]]
        u[i]=mul(u[i],I[u[i,i]])
        c=u[:,i].copy();c[i]=0
        u^=mul(c[:,None],u[i])
    eq(u[:,:n],eye(n,dtype=np.int32))
    inv=u[:,n:];v=zeros_like(inv)
    for k in range(n):v^=mul(Mtx[:,k,None],inv[k])
    eq(v,eye(n,dtype=np.int32))
    return inv.tolist()

def scatter(s,p,a,f,dst,begin):
    q=len(f)
    if not q:return
    mat=table(q+1)
    for k in range(begin,q+1):
        t,close=hold(s,f,powrow(k,q))
        axpy(s,a,p,k)
        ag.spread(s,p,t,dst,mat[k][1:])
        axpy(s,a,p,k)
        close()

def stream(s,n,tape,p,debts):
    a=tape[n];f=tape[n-1::-2];h=tape[n-2::-2] if n>=2 else []
    tick=s.t_count();c=s.alloc(1)
    # F0*p=0, hence [F0=p=0] is just [F0+p=0].
    assert not (bit_or(s,f[0])&bit_or(s,p))
    add(s,p,f[0]);zero(s,f[0],c);add(s,p,f[0])
    z,_=mask(s,c,a)
    add(s,z,a)
    target=s.alloc(12)
    out=[target]+h
    # (p + a X)F. Constant p F0 is identically zero, so the 0 point is free.
    scatter(s,p,a,f,out[:len(f)],1)
    if n%2==0:
        add(s,p,out[-2])
        add(s,a,out[-1])
    add(s,z,a)
    s.swap(a,target);s.swap(p,z)
    debts[n]=(s.hmr(target),s.hmr(z),s.hmr(c))
    cost=s.t_count()-tick
    assert cost==42*len(f)+23 and s.live==852
    return dict(n=n,T=cost)
def bit_or(s,reg):
    v=0
    for i in reg:v|=s.v[i]
    return v

def rewind(s,n,tape,p,debts):
    a=tape[n];f=tape[n-1::-2];h=tape[n-2::-2] if n>=2 else []
    tick=s.t_count()
    b=s.alloc(1);r=s.alloc(1)
    zero(s,f[0],b);s.cx(b,r);zero(s,a,r,b)
    ma,mp,mc=debts.pop(n)
    s.pay_z(mc[0],b);s.pay_z(mc[0],r);s.settle(mc)
    def pivot():
        if n==1:return
        if n==2:s.cx(b,f[0][0]);return
        for i,j in zip(f[1],f[0]):s.ccx(b,i,j)
    pivot()
    u=make(s,f[0],False)
    scale(s,f[0],u,a,True)
    if n>=2:
        select_coeff(s,f,r,n,a,h[0])
        filtered(s,r,f[0],u,h[0],True)
    clear(s,f[0],u,False)
    pivot()
    cswap(s,b,a,p)
    if n>=2:cswap(s,r,a,h[0])
    if n>=4:
        s.cx(r,b);s.x(b)
        w,finish=mask(s,b,a)
        if n%2==0:
            add(s,w,h[-1])
            if n>=6:add(s,p,h[-2])
        scatter(s,p,w,f[2:],h[1:len(f)-1],0)
        finish();s.x(b);s.cx(r,b)
    for group,reg in ((ma,a),(mp,p)):
        for maskbit,q in zip(group,reg):s.pay_z(maskbit,q)
        s.settle(group)
    s.x(r);zero(s,p,r);zero(s,f[0],b)
    s.release(r);s.release(b)
    assert s.live==852
    return dict(n=n,T=s.t_count()-tick)
def test(t):
    x=t.T.copy()
    ok,jumped,num=valid13(x)
    assert ok.all()
    ref=reference(x)
    words=[list(range(12*i,12*(i+1))) for i in range(70)]
    n=t.shape[0]
    s=g.ExactGateSim(pack(x),n,49,840)
    before=s.v.copy()
    p=s.alloc(12)
    debts={}
    f=[stream(s,k,words,p,debts) for k in range(1,70)]
    s.release(p)
    assert s.live==s.base_live and all(s.v[i]==0 for i in s.spare)
    pending=len(s.hmr_targets)
    assert pending==25*69
    # Reverse the physical rows into ascending coefficients of D[1:] and V.
    w=words[::-1];order=w[::2][::-1]+w[1::2][::-1]
    equal(s,order,ref)
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,840);after=s.ops.copy()
    p=s.alloc(12)
    b=[rewind(s,k,words,p,debts) for k in range(69,0,-1)]
    s.release(p)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert sum((i+1)//2 for i in range(1,70))==1225
    assert not debts and a==42*1225+23*69 and s.t_count()-a==73671,(len(debts),a,s.t_count()-a)
    rec.update(input_sha=sha(t),output_sha=sha(ref.astype(np.uint16)),jumps=int(num.sum()),
               jumped_cases=pop(jumped),ledger=f,closing=b[::-1],open_signs_at_phase=pending)
    print('VERIFIED',n,rec['peak_Q'],a,s.t_count()-a,rec['sign_lane_pairs'],rec['jumps'],flush=True)
    return rec
def main():
    check7()
    q='--fast' in sys.argv
    src=data6()
    if q:src=src[-850:]
    t=np.zeros((len(src),70),np.uint16)
    cohorts={}
    for pos,u in pieces(src,4096):
        x,_=transfer(u[:70],Counter());t[pos:pos+x.shape[1]]=x.T

    valid,jumped,num=valid13(t.T)
    if not q:
        for k in ('weighted','historical','directed'):
            sl=COHORTS[k]
            v=hashlib.sha256(canonical_bytes(t[sl].T)).hexdigest()
            assert v==read(R9/'receipts'/'stieltjes.json')['VERIFIED']['cohorts'][k]['hashes']['raw_quotients']
            cohorts[k]=dict(rows=len(t[sl]),eligible=pop(valid[sl]),exceptional=pop(~valid[sl]),
                            jump3=int(num[sl][valid[sl]].sum()))
        assert valid[:102414].all()
    # Also include triples at each start, at first/last positions, with
    # leading zero and nonzero heads, and every even terminal degree.
    rng=np.random.default_rng(9988)
    r=1 if q else 40
    artificial=[]
    for i in range(68):
        c=rng.integers(1,4096,size=(r,70),dtype=np.uint16)
        c[:,i]=0
        if i%2:c[:,i+2]=0
        artificial.append(c)
    for k in range(36):
        c=rng.integers(1,4096,size=(r,70),dtype=np.uint16)
        c[:,2*k:]=0
        artificial.append(c)
    art=test(np.vstack(artificial))
    main=test(t[valid])
    if not q:
        assert cohorts['weighted']['jump3']==1489
        assert main['forward_T']==art['forward_T']
        old=read(R9/'receipts'/'fixed13.json')['VERIFIED']
        assert old['cohorts']==cohorts
        for k,r in [('synthetic',art),('physical',main)]:
            for f in ('input_sha','output_sha','return_T','jumps','jumped_cases','rows'):
                assert r[f]==old[k][f]
        gain=old['physical']['forward_T']-main['forward_T']
        finish9('defer13',dict(cohorts=cohorts,physical=main,synthetic=art,local_drop_T=gain,
            scope='Single-product forward and delayed phase debts for the same fixed program. Includes all supported stops, jumps of 3 and reverse. Longer jumps require another circuit.'),
            dict(missing=['extraction of quotient tape','gaps of length 5 or greater','weighted reciprocal and Chien','global gate tests'],
                 new_score=None,net_saving=None,full_Q=None,full_T=None,build=False))
if __name__=='__main__':main()
