# SPDX-License-Identifier: Apache-2.0
"""Fixed 70-clock program for one- and three-position Stieltjes blocks.
The inverse reconstructs the input tape from the output, no look-ahead
decisions are supplied to either circuit. Polynomial kernels import the
Apache-2.0 gate simulator of earlier DQI studies.
"""
from stieltjes import *
from transfer import transfer
from pivot import g,bitpack,add,zero,xorprod,payprod
from chart import pack,equal,axpy,vdm,powrow,hold
from unit import mask,scale
from pair import cswap
from rows35 import make,clear
from max_hmr import check as core
from padded import unpack

def filtered(s,r,lam,u,y,back):
    # y *= lam on r only. HMR for the masked input y uses the masked output.
    v,_=mask(s,r,y)
    add(s,v,y)
    xorprod(s,u if back else lam,v,y)
    ms=s.hmr(v)
    w,finish=mask(s,r,y)
    payprod(s,lam if back else u,w,ms)
    s.settle(ms);finish()

def select_coeff(s,f,r,n,x,y):
    # y += x*(F1 if r=0, F2 otherwise), with implicit 0/1 endpoints.
    i1=f[1] if len(f)>1 else 1
    i2=f[2] if len(f)>2 else int(n==4)
    if n==2:
        for i,j in zip(x,y):
            s.cx(i,j);s.ccx(r,i,j)
        return
    assert isinstance(i1,list)
    if isinstance(i2,list):add(s,i2,i1)
    elif i2:s.x(i1[0])
    u,done=mask(s,r,i1)
    if isinstance(i2,list):add(s,i2,u)
    elif i2:s.x(u[0])
    add(s,i1,u)
    xorprod(s,x,u,y)
    add(s,i1,u)
    if isinstance(i2,list):add(s,i2,u)
    elif i2:s.x(u[0])
    done()
    if isinstance(i2,list):add(s,i2,i1)
    elif i2:s.x(i1[0])

def high(s,n,f,g0,a,p,b,r):
    # w = a except during the second clock, p is live only on clock 3.
    # G[j] += w F[j+1] + p F[j+2] for j>=1.
    if n<4:return
    s.cx(r,b);s.x(b)
    w,finish=mask(s,b,a)
    if n%2==0:
        add(s,w,g0[-1])
        if n>=6:add(s,p,g0[-2])
    src=f[2:];dest=g0[1:1+len(src)];q=len(src)
    if q:
        # product (p+wX)*sum_j F[j+2] X^j, coefficients 1 through q.
        # All q+1 public interpolation points account for physical products.
        mat=vdm(q+1)
        for k in range(q+1):
            t,close=hold(s,src,powrow(k,q))
            axpy(s,w,p,k)
            ag.spread(s,p,t,dest,mat[k][1:])
            axpy(s,w,p,k);close()
    finish();s.x(b);s.cx(r,b)
def step(s,n,tape,p,back):
    a=tape[n];f=tape[n-1::-2];h=tape[n-2::-2] if n>=2 else []
    assert len(f)==(n+1)//2 and len(h)==n//2
    tick=s.t_count()
    b=s.alloc(1);r=s.alloc(1)
    zero(s,f[0],b)
    def incoming():
        s.x(r);zero(s,p,r)
    def outgoing():
        s.cx(b,r);zero(s,a,r,b)
    def rotate():
        if back:cswap(s,b,a,p)
        if n>=2:cswap(s,r,a,h[0])
        if not back:cswap(s,b,a,p)
    def pivot():
        # lambda is F0 on ordinary clocks and F1 during a three-block.
        # At clock 2 the input being scaled is identically zero.
        if n==1:return
        if n==2:s.cx(b,f[0][0]);return
        for i,j in zip(f[1],f[0]):s.ccx(b,i,j)
    if not back:
        incoming();high(s,n,f,h,a,p,b,r);rotate()
    else:outgoing()
    mid=s.t_count()
    pivot()
    u=make(s,f[0],False)
    if back:scale(s,f[0],u,a,True)
    if n>=2:
        if not back:filtered(s,r,f[0],u,h[0],False)
        select_coeff(s,f,r,n,a,h[0])
        if back:filtered(s,r,f[0],u,h[0],True)
    if not back:scale(s,f[0],u,a,False)
    clear(s,f[0],u,False)
    pivot()
    low=s.t_count()-mid
    if back:
        rotate();high(s,n,f,h,a,p,b,r);incoming()
    else:outgoing()
    zero(s,f[0],b)
    s.release(r);s.release(b)
    assert not s.hmr_targets and s.live==852
    return dict(n=n,T=s.t_count()-tick,low_T=low)

def valid13(x):
    # Check the supported language before generating a test. No skip logic
    # or indexing from here is ever used in the gate sequence.
    n=x.shape[1];off=np.zeros(n,np.int32);ok=np.ones(n,bool)
    skip=np.zeros(n,bool);jumps=np.zeros(n,np.int32)
    for i in range(70):
        hit=(off==i)&ok
        bad=hit&(x[i]==0)
        off[hit]+=1
        if not bad.any():continue
        terminal=bad&~x[i:].any(axis=0)
        off[terminal]=70
        long=bad&~terminal
        if i+2<70:
            good=long&(x[i+1]!=0)
            skip[good]=True;jumps[good]+=1;off[good]=i+3
            long&=~good
        ok[long]=False
    return ok,skip,jumps
def reference(x):
    # Parse complete blocks; final unused coefficients are zero extensions.
    N=x.shape[1];y=blank(71,N);y[0]=1;off=np.zeros(N,np.int32)
    for n in range(70):
        ix=np.flatnonzero(off==n)
        if not len(ix):continue
        a,b=wc(n)
        for ell,ss in groups(first(x[n:,ix])):
            ids=ix[ss]
            if ell==70-n:continue
            assert ell in (0,1)
            h=2*ell+1
            w=y[:a,ids];u=y[36:36+b,ids];d=x[n+ell:n+h,ids]
            y[:,ids]=encode_rows(plus(prod(w,d),sh(u,ell+1)),sh(w,ell))
            off[ids]+=h
    assert not (off%2).any()
    result=blank(70,N)
    for k,i in groups(off//2):
        result[:k,i]=y[:k,i][::-1]
        result[35:35+k,i]=y[36:36+k,i][::-1]
    return result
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
    f=[step(s,k,words,p,False) for k in range(1,70)]
    s.release(p);s.check_clean()
    # Reverse the physical rows into ascending coefficients of D[1:] and V.
    w=words[::-1];order=w[::2][::-1]+w[1::2][::-1]
    equal(s,order,ref)
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,840);after=s.ops.copy()
    p=s.alloc(12)
    b=[step(s,k,words,p,True) for k in range(69,0,-1)]
    s.release(p)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert f==b[::-1]
    rec.update(input_sha=sha(t),output_sha=sha(ref.astype(np.uint16)),jumps=int(num.sum()),
               jumped_cases=pop(jumped),ledger=f)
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
        if q:eq(x,get_tape(u[:70],Counter()))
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
        finish9('fixed13',dict(cohorts=cohorts,physical=main,synthetic=art,
            scope='Fixed 70-clock synthesis from the tape. Includes all supported stops, jumps of 3 and reverse. Longer jumps require another circuit.'),
            dict(missing=['extraction of quotient tape','gaps of length 5 or greater','weighted reciprocal and Chien','global gate tests'],
                 new_score=None,net_saving=None,full_Q=None,full_T=None,build=False))
if __name__=='__main__':main()
