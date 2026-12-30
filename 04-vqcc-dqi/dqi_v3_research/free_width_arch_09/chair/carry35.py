# SPDX-License-Identifier: Apache-2.0
"""A complete three-coefficient interpolation for every paired forward clock.
All discarded multipliers are reconstructed and paid on the inverse traversal.
"""
from paired_gates import *

def front(s,m,words,debts):
    if not m:return tick(s,0,words,False)
    k=s.t_count()
    L=2*m+1
    x,y=layout(m);x=[words[i] for i in x];y=[words[i] for i in y]
    a,b=words[L:L+2]
    c,w=words[L+2:L+4] if m<34 else (None,None)
    debt={};debts[m]=debt
    z=s.alloc(12)
    if w is not None:
        j=s.alloc(1)
        zero(s,a,j);zero(s,a+b,j)
        # a,b,c,w,z -> beta,gamma+1,0,0,alpha on a double jump.
        cswap(s,j,a,b);cswap(s,j,b,c)
        cswap(s,j,w,z);cswap(s,j,z,b);cswap(s,j,z,a)
        s.cx(j,b[0])
        debt['j']=s.hmr(j)
    Z=s.alloc(1)
    zero(s,x[0],Z)
    h2=s.alloc(12)
    # Set the degree-two coefficient to 1 precisely on the completion tick.
    s.cx(Z,h2[0]);zero(s,a,h2[0],Z)
    if m>=2:
        tau=s.alloc(1)
        s.x(Z);zero(s,y[0],tau,Z);s.x(Z)
        s.cx(tau,b[0])
        # Only the coefficients of degree >=4 use the carried lift.
        for src,dst in [(x[0],h2),(x[1],y[0])]:
            for i,l in zip(src,dst):s.ccx(tau,i,l)
        debt['tau']=s.hmr(tau)
    h1=s.alloc(12)
    cswap(s,Z,a,h1);cswap(s,Z,b,h2)
    debt['Z']=s.hmr(Z)
    cost0=s.t_count()
    out=[h1,h2]+y
    # Degree 0 of (z+aX+bX²)F is zero except on a jump. Its destination
    # c is clean on that branch. It cancels exactly on the ordinary branch.
    if c is not None:out=[c]+out
    mat=table(m+3)
    for t in range(int(c is None),m+3):
        value,restore=hold(s,x,powrow(t,m+1))
        axpy(s,a,z,t);axpy(s,b,z,M.mul(t,t))
        ag.spread(s,z,value,out,mat[t][int(c is None):])
        axpy(s,b,z,M.mul(t,t));axpy(s,a,z,t)
        restore()
    count=s.t_count()-cost0
    assert count==42*(m+3-int(c is None))
    debt['a']=s.hmr(a,release=False);debt['b']=s.hmr(b,release=False)
    s.swap(a,h1);s.swap(b,h2);s.release(h1);s.release(h2)
    if c is not None:
        j=s.alloc(1);s.x(j);zero(s,z,j)
        cswap(s,j,a,w)
        debt['j2']=s.hmr(j)
    debt['z']=s.hmr(z)
    assert s.live==852
    return dict(m=m,T=s.t_count()-k,polynomial_T=count)

def pay(s,ms,w):
    for hh,i in zip(ms,w,strict=True):s.pay_z(hh,i)
    s.settle(ms)
def closing_tail(s,m,x,y,a,b,w,j,Z,ds):
    back=True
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
    tap()
    if m>=2:
        s.pay_z(ds['tau'][0],b[0])
        tilt()
        pay(s,ds['tau'],[b[0]])
    for key,reg in [('z',z),('a',a),('b',b)]:pay(s,ds[key],reg)
    if m>=2:
        add_polynomial(s,z,a,b,x[2:],y[1:]);tilt()
    middle()
    if w is not None:
        cswap(s,j,z,a);cswap(s,j,z,b);s.cx(j,z[0]);finish()
    else:s.release(z)
    cswap(s,Z,t,b);cswap(s,Z,x[0],a);s.release(t)

def backstep(s,m,words,debts):
    if not m:return tick(s,0,words,True)
    k=s.t_count();ds=debts.pop(m)
    L=2*m+1
    x,y=layout(m);x=[words[i] for i in x];y=[words[i] for i in y]
    a,b=words[L:L+2];c,w=words[L+2:L+4] if m<34 else (None,None)
    j=s.alloc(1);Z=s.alloc(1)
    zero(s,x[0],Z)
    pay(s,ds['Z'],[Z])
    if w is not None:
        zero(s,a,j);zero(s,a+c,j)
        pay(s,ds['j'],[j]);pay(s,ds['j2'],[j])
        cswap(s,j,a,c);cswap(s,j,b,w)
    low(s,m,x,a,b,w,j,Z,True)
    closing_tail(s,m,x,y,a,b,w,j,Z,ds)
    if w is not None:
        cswap(s,j,b,c);cswap(s,j,a,b)
        zero(s,a,j);zero(s,a+b,j)
    zero(s,x[0],Z)
    s.release(j);s.release(Z)
    return dict(m=m,T=s.t_count()-k)

def exercise(t,out):
    N=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(71)]
    s=g.ExactGateSim(pack(np.vstack((homogeneous(N),t.T))),N,37,852)
    before=s.v.copy()
    debts={}
    f=[front(s,i,regs,debts) for i in range(35)]
    assert s.live==852 and all(s.v[i]==0 for i in s.spare)
    pending=len(s.hmr_targets)
    assert pending==sum(len(v) for group in debts.values() for v in group.values())
    equal(s,regs,out.T)
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    b=[backstep(s,i,regs,debts) for i in range(34,-1,-1)]
    rec=ag.measurement(s,before,phase,ops,mid,N,a,s.t_count()-a,after)
    assert not debts
    rec.update(ledger=f,closing=b[::-1],open_signs_at_phase=pending,input_sha=sha(t),output_sha=sha(out))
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
    if not fast:
        base=read(R9/'receipts'/'paired_gates.json')['VERIFIED']
        assert counts==base['cohorts']
        for k,r in [('synthetic',art),('physical',main)]:
            for field in ('input_sha','output_sha','return_T','rows'):assert r[field]==base[k][field]
        drop=base['physical']['forward_T']-main['forward_T']
        assert drop>0
        finish9('carry35',dict(physical=main,synthetic=art,cohorts=counts,local_drop_T=drop,
       scope='35 fixed paired clocks from already extracted tape, including ordinary, two-degree jumps and any even stop. Output chart retains final tilt or shifts.'),
       dict(missing=['extraction of paired tape','gaps of length three or greater on wires','terminal alignment and weighted scan','global gates'],
            full_T=None,full_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
