# SPDX-License-Identifier: Apache-2.0
"""Physical frames bracketing the common order-17 solve. No solver cost assigned.
The two tests start on separate real rows and end at the actual internal boundary.
"""
from terminal_sweep import *
from unified import rem
import math

def flags(s,a,b,exponent,eta):
    # Prefix i means that both A and B have their first i coefficients zero.
    chain=[None]
    for i in range(17):
        t=s.alloc(1);zero(s,a[i],t,chain[-1]);s.cx(t,eta)
        q=s.alloc(1);zero(s,b[i],q,t);s.cx(q,eta)
        for j,k in enumerate(exponent):
            if ((i+1)^i)>>j&1:s.cx(q,k)
        zero(s,a[i],t,chain[-1]);s.release(t)
        chain.append(q)
    zero(s,a[17],eta,chain[-1])
    for i in range(16,-1,-1):
        q=chain.pop()
        t=s.alloc(1);zero(s,a[i],t,chain[-1])
        zero(s,b[i],q,t);s.release(q)
        zero(s,a[i],t,chain[-1]);s.release(t)

def rotate(s,word,exp,right):
    n=len(word)
    for j,c in enumerate(exp):
        stride=(-1 if right else 1)*(1<<j)
        g0=math.gcd(n,stride)
        for u in range(g0):
            q=[(u+v*stride)%n for v in range(n//g0)]
            for a,b in zip(q,q[1:]):cswap(s,c,word[a],word[b])

def transform(s,w,row,exp,eta,post,back):
    d=w[:36];a=d[::2];b=d[1::2]
    tick=s.t_count()
    if not back:
        sqrt_words(s,d);flags(s,a,b,exp,eta)
    first=s.t_count()
    def lift_A():
        if back:rotate(s,a,exp,True)
        for u,v in zip(a,b):
            for i,j in zip(u,v):s.ccx(eta,j,i)
        if not back:rotate(s,a,exp,False)
    def prepare():
        if post:
            # From the inputs to the last triangular operator back to the
            # two right-hand sides. The extra coordinate T is unchanged.
            a1=row[1:34:2][::-1];a2=row[:34:2][::-1]
            for z in (a1,a2):rotate(s,z,exp,not back)
        else:
            if not back:sqrt_words(s,row)
            u=make(s,b[17],False)
            h=row[34]
            if not back:scale(s,b[17],u,h,True)
            for x,y in zip(row[:34:2],b):xorprod(s,h,y,x)
            if back:scale(s,b[17],u,h,False)
            clear(s,b[17],u,False)
            if back:sqrt_words(s,row,True)
    lift_A()
    cut=s.t_count()
    prepare()
    end=s.t_count()
    if back:
        flags(s,a,b,exp,eta);sqrt_words(s,d,True)
    return dict(control=first-tick+s.t_count()-end,shift_A=cut-first,rhs=end-cut,total=s.t_count()-tick)

def exercise(R,P,post):
    n=len(R);regs=[list(range(i*12,(i+1)*12)) for i in range(71)]
    d=R[:,:36].T.astype(np.int32)
    inp=R[:,36:71].T if post else P.T
    s=g.ExactGateSim(pack(np.vstack((d,inp))),n,37,852)
    before=s.v.copy()
    row=regs[36:];ex=s.alloc(5);eta=s.alloc(1)
    f=transform(s,regs,row,ex,eta,post,False)
    assert s.live==858 and not s.hmr_targets
    _,b,shift,v,e=ref.inputs(d)
    equal(s,regs[:36:2],v);equal(s,regs[1:36:2],b)
    for i,c in enumerate(ex+[eta]):
        bits=(e if i==5 else ((shift>>i)&1)).astype(np.uint8)
        assert s.v[c]==int.from_bytes(np.packbits(bits,bitorder='little').tobytes(),'little')
    p0=ref.sqrt_table[P.T]
    r=rem(p0[::2],b);w=p0[1::2];t=mul(p0[34],I[b[17]])
    if post:
        y=inp.astype(np.int32)
        alpha=ref.strip(y[1:34:2][::-1],shift,True)
        beta=ref.strip(y[:34:2][::-1],shift,True)
        equal(s,row[1:34:2][::-1],alpha);equal(s,row[:34:2][::-1],beta)
        # Exact boundary on which the unsynthesized solve must act.
        for i in range(0,n,2048):
            sl=slice(i,i+2048)
            for z,x in ((alpha,r),(beta,w)):
                eq(rem(prod(v[:,sl],z[:,sl]),b[:,sl]),x[:,sl])
        eq(y[-1],t)
        xout,yout=alpha,beta
    else:
        equal(s,row[:34:2],r);equal(s,row[1:34:2],w)
        xout,yout=r,w
    equal(s,[row[34]],t[None,:])
    # Hash a fixed convention V,B,R1,R2,T and six bit controls as u16.
    name=hashlib.sha256()
    for i in range(0,n,4096):
        sl=slice(i,i+4096)
        name.update(canonical_bytes(np.vstack((v[:,sl],b[:,sl],xout[:,sl],yout[:,sl],t[sl],shift[sl]+32*e[sl]))))
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    other=transform(s,regs,row,ex,eta,post,True)
    assert f==other
    s.release(eta);s.release(ex)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(ledger=f,boundary_sha256=name.hexdigest(),solver_live_Q=858,budget_remaining_Q=31)
    print('VERIFIED',post,n,rec['peak_Q'],a,rec['ledger'],rec['sign_lane_pairs'],flush=True)
    return rec
def sample():
    src=data6()[-850:,:70].T.astype(np.int32)
    t,m=ref.paired(src,Counter());d,p,b,m,ok=ref.reference(t)
    y,h=ref.forward(d,p,Counter())
    return np.vstack((d,h,y)).T.astype(np.uint16),p.T.astype(np.uint16)
def main():
    check7();fast='--fast' in sys.argv
    if fast:R,P=sample()
    else:
        src=read(R9/'receipts'/'terminal35.json')['VERIFIED']
        loc=R9/'tmp'/'terminal35-u16.bin';locp=R9/'tmp'/'terminal35-P.bin'
        assert digest(loc)==src['fixture_sha256'] and digest(locp)==src['P_sha256']
        R=np.memmap(loc,dtype='<u2',mode='r',shape=(103078,106))
        P=np.memmap(locp,dtype='<u2',mode='r',shape=(103078,35))
    pre=exercise(R,P,False);post=exercise(R,P,True)
    if fast:return
    finish9('frame35',dict(pre=pre,post=post,fixture_sha256=src['fixture_sha256'],P_sha256=src['P_sha256'],
              scope='Two disjoint physical interfaces for the same common degree-17 solve. The solve and its adjoint are not replaced with an oracle.'),
              dict(missing=['solver with 31 scratch qubits','tape, long jumps, scan and global accounting'],
                    full_T=None,full_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
