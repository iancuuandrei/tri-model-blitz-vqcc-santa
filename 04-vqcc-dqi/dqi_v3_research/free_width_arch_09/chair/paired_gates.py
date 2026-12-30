# SPDX-License-Identifier: Apache-2.0
"""Fixed 35-clock synthesis with a two-word peek inside the tape.
No external degree, no supplied jump flag, every sign checked separately.
"""
from double35 import paired,normal,layout,target
from defer13 import *
from fixed13 import filtered
from pivot import zero
from chart import hold,axpy,powrow

def add_polynomial(s,z,a,b,src,dst):
    # Accumulate positions 2..q+1 of (z+aX+bX²)*src by interpolation.
    q=len(src)
    if not q:return
    assert len(dst)==q
    W=table(q+2)
    for k in range(q+2):
        t,close=hold(s,src,powrow(k,q))
        axpy(s,a,z,k);axpy(s,b,z,M.mul(k,k))
        ag.spread(s,z,t,dst,W[k][2:])
        axpy(s,b,z,M.mul(k,k));axpy(s,a,z,k)
        close()

def tail(s,m,x,y,a,b,w,j,Z,back):
    if not m:return
    # The low word of x is not part of this product. On a pause it is 0.
    # It stores a while the second hidden word is parked on a clean row.
    t=s.alloc(12)
    cswap(s,Z,x[0],a);cswap(s,Z,t,b)
    if w is not None:
        z,finish=mask(s,j,w)
        s.cx(j,z[0]);cswap(s,j,z,b);cswap(s,j,z,a)
    else:z=s.alloc(12)
    def middle():
        # Add X when x0 was zero and a was nonzero. After parking, the
        # latter is tested on x0. Both inactive clocks keep b at zero.
        s.cx(Z,b[0]);zero(s,x[0],b[0],Z)
    def tap():
        if m>=3 and w is not None:xorprod(s,z,x[3],y[0])
        if m>=2:xorprod(s,a,x[2],y[0])
        xorprod(s,b,x[1],y[0])
    def tilt():
        # The marker is the actual first cofactor word, never an overwritten bit.
        s.x(Z);zero(s,y[0],b[0],Z);s.x(Z)
    middle()
    if back:tap()
    if m>=2:
        tilt();add_polynomial(s,z,a,b,x[2:],y[1:]);tilt()
    if not back:tap()
    middle()
    if w is not None:
        cswap(s,j,z,a);cswap(s,j,z,b);s.cx(j,z[0]);finish()
    else:s.release(z)
    cswap(s,Z,t,b);cswap(s,Z,x[0],a);s.release(t)

def low(s,m,x,a,b,w,j,Z,back):
    q=x[0]
    s.cx(Z,q[0])
    u=make(s,q,False)
    def gated(flag,alpha,src,dst):
        t,done=mask(s,flag,alpha)
        xorprod(s,t,src,dst);done()
    def second():
        if m:
            s.x(Z);gated(Z,a,x[1],b);s.x(Z)
    def third():
        if w is None:return
        if not back:
            s.cx(j,w[0])
            filtered(s,j,q,u,w,False)
        if m:gated(j,b,x[1],w)
        if m>=2:gated(j,a,x[2],w)
        if back:
            filtered(s,j,q,u,w,True)
            s.cx(j,w[0])
    if not back:
        third();scale(s,q,u,b,False);second();scale(s,q,u,a,False)
    else:
        scale(s,q,u,a,True);second();scale(s,q,u,b,True);third()
    clear(s,q,u,False)
    s.cx(Z,q[0])

def tick(s,m,words,back):
    L=2*m+1
    x,y=layout(m);x=[words[i] for i in x];y=[words[i] for i in y]
    a,b=words[L:L+2]
    c,w=words[L+2:L+4] if m<34 else (None,None)
    k=s.t_count()
    j=s.alloc(1);Z=s.alloc(1)
    def marker(other):
        if c is not None:
            zero(s,a,j);zero(s,a+other,j)
    def before():
        if c is not None:
            if back:cswap(s,j,b,c)
            cswap(s,j,a,b)
            if not back:cswap(s,j,b,c)
    def after():
        if c is not None:
            cswap(s,j,a,c);cswap(s,j,b,w)
    zero(s,x[0],Z);marker(c if back else b)
    if back:after()
    else:before()
    time=s.t_count()
    if back:low(s,m,x,a,b,w,j,Z,True)
    else:tail(s,m,x,y,a,b,w,j,Z,False)
    split=s.t_count()
    if back:tail(s,m,x,y,a,b,w,j,Z,True)
    else:low(s,m,x,a,b,w,j,Z,False)
    end=s.t_count()
    if back:before()
    else:after()
    marker(b if back else c);zero(s,x[0],Z)
    s.release(j);s.release(Z)
    assert s.live==852 and not s.hmr_targets
    l,h=split-time,end-split
    return dict(m=m,T=s.t_count()-k,low_T=l if back else h,tail_T=h if back else l)

def exercise(t,out):
    N=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(71)]
    s=g.ExactGateSim(pack(np.vstack((homogeneous(N),t.T))),N,37,852)
    before=s.v.copy()
    f=[tick(s,i,regs,False) for i in range(35)]
    s.check_clean()
    equal(s,regs,out.T)
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    b=[tick(s,i,regs,True) for i in range(34,-1,-1)]
    rec=ag.measurement(s,before,phase,ops,mid,N,a,s.t_count()-a,after)
    assert f==b[::-1]
    rec.update(ledger=f,input_sha=sha(t),output_sha=sha(out))
    print('VERIFIED',N,rec['peak_Q'],a,s.t_count()-a,rec['sign_lane_pairs'],flush=True)
    return rec

def artificial(fast):
    rng=np.random.default_rng(970927)
    rows=[]
    r=1 if fast else 37
    for m in range(35):
        # Abrupt terminal at 0 to 34, including A0=1 still implicit.
        t=rng.integers(1,4096,size=(r,70),dtype=np.uint16)
        t[:,2*m:]=0;rows.append(t)
    for m in range(34):
        for style in range(3):
            t=rng.integers(1,4096,size=(r,70),dtype=np.uint16)
            t[:,2*m]=0
            if style==1:t[:,2*m+4:]=0
            if style==2:
                t[:,2*m+2:2*m+4]=0
                if m<32:t[:,2*m+4]=0
            rows.append(t)
    t=np.vstack(rows)
    a,b,m,ok,j=normal(t.T.astype(np.int32))
    assert ok.all();y=target(a,b,m).T.astype(np.uint16)
    return exercise(t,y)

def main():
    check7();fast='--fast' in sys.argv
    counts={};tt=[];yy=[]
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if fast and name=='weighted':src=src[-256:]
        hh=Hs('supported_tape','boundary');passed=0;jumps=0
        for pos,s in pieces(src,4096):
            t,m=paired(s[:70],Counter());a,b,k,ok,j=normal(t);eq(k,m)
            y=target(a[:,ok],b[:,ok],m[ok])
            tt.append(t[:,ok].T.astype(np.uint16));yy.append(y.T.astype(np.uint16))
            jumps+=int(j[ok].sum());passed+=pop(ok)
            for z,v in zip(hh.values(),(t[:,ok],y)):z.update(canonical_bytes(v))
        sums=hexes(hh)
        if not fast:
            old=read(R9/'receipts'/'double35.json')['VERIFIED']['cohorts'][name]
            assert old['supported']==passed and old['events']['first']==jumps
            for key,v in sums.items():assert v==old['hashes'][key]
        counts[name]=dict(rows=len(src),passed=passed,excluded=len(src)-passed,jump2=jumps,hashes=sums)
    if not fast:assert counts['weighted']['excluded']==0 and counts['historical']['excluded']==0
    art=artificial(fast)
    t=np.vstack(tt);y=np.vstack(yy);del tt,yy
    main=exercise(t,y)
    assert main['ledger']==art['ledger']
    finish9('paired_gates',dict(physical=main,synthetic=art,cohorts=counts,
       scope='35 fixed paired clocks from already extracted tape, including ordinary, two-degree jumps and any even stop. Output chart retains final tilt or shifts.'),
       dict(missing=['extraction of paired tape','gaps of length three or greater on wires','terminal alignment and weighted scan','global gates'],
            full_T=None,full_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
