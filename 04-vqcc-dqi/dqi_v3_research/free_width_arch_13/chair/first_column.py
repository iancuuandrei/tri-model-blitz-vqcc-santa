# SPDX-License-Identifier: Apache-2.0
"""First column of the q-adic continuant, directly in X^h padded form.
A single design for idle and active clocks without a supplied support size.
"""
from placed import *
from defer13 import table
from chart import ops as linear_ops
def split(s,z,back=False):
    for i in (range(2,len(z)) if back else range(len(z)-1,1,-1)):
        add(s,z[i],z[i-1]);axpy(s,z[i],z[i-2],2048)

def evalmul(s,d,B,z,quo):
    m=len(z)
    for k,line in enumerate(table(m)):
        u,done=hold(s,B,powrow(k,len(B)))
        axpy(s,d[1],d[0],k)
        if quo:
            q=M.mul(k,k)^k^2048
            line=[M.div(v,q) for v in line]
        ag.spread(s,u,d[0],z,line)
        axpy(s,d[1],d[0],k)
        done()

@cache
def adjustment(m):
    # For A=q Z + a with deg a<2, add the interpolation at k=0..m-1
    # of a(k)/q(k) to Z before the quotient restoration.
    out=blank(m,2)
    for k,line in enumerate(table(m)):
        u=M.inv(M.mul(k,k)^k^2048)
        out^=mul(np.asarray(line,dtype=np.int32)[:,None],np.array([[u,M.mul(u,k)]],np.int32))
    return out.tolist()

def first_clock(s,d,B,rev):
    if not rev:zero(s,both(d),B[0][0])
    zero(s,B[0],d[1][0])
    if rev:zero(s,both(d),B[0][0])

def ascend(s,d,B,G):
    # Idle input is (X^m,0). Temporarily set it to the zero pair.
    m=len(G)
    zero(s,both(d),B[-1][0])
    a=s.alloc(24);A=[a[:12],a[12:]]+G
    split(s,A,True)
    evalmul(s,d,B,A,False)
    s.swap(a,both(d));debt=s.hmr(a)
    A=d+G
    split(s,B)
    zero(s,both(B[:2]),A[-1][0])
    split(s,B,True)
    return debt

def descend(s,d,B,G,debt):
    m=len(G);A=d+G
    split(s,B);unit=B[:2]
    z=s.alloc(1);zero(s,both(unit),z)
    s.cx(z,A[-1][0]);s.cx(z,unit[0][0])
    split(s,A)
    for row,t in zip(adjustment(m),G,strict=True):
        for v,x in zip(row,d,strict=True):
            if v:axpy(s,x,t,v)
    h=mul_digit(s,unit,d,True)
    pt.narrow(s,unit,[(d,(h[:12],h[12:]),False,True)],False)
    pt.pay(s,debt,both(d))
    s.cx(z,unit[0][0]);split(s,B,True)
    s.cx(z,B[-1][0])
    zero(s,both(d),z);s.release(z)
    evalmul(s,d,B,G,True)

def synth(s,regs,expected=None):
    pending_at_start=len(s.hmr_targets)
    e=s.alloc(12);s.x(e[0])
    B,G=[e],[];debt=[]
    for m in range(35):
        d=regs[68-2*m:70-2*m]
        start=s.t_count()
        if m:
            h=ascend(s,d,B,G)
            assert s.t_count()-start==46+42*(m+2)
        else:
            first_clock(s,d,B,False);h=[]
            assert s.t_count()-start==34
        debt.append((d,B,G,h))
        B,G=d+G,B
        no_scratch(s)
    assert len(B)==36 and len(G)==35
    assert len(s.hmr_targets)==pending_at_start+34*24
    return B+G,(e,debt),0

def undo(s,regs,stash):
    e,debt=stash
    for m in range(34,-1,-1):
        d,B,G,h=debt[m]
        start=s.t_count()
        if m:
            descend(s,d,B,G,h)
            assert s.t_count()-start==46+42*m+372
        else:first_clock(s,d,B,True)
        no_scratch(s)
    s.x(e[0]);s.release(e)
    return 0

def fixture(quick):
    q=read(ROOT13/'receipts'/'placed.json')['VERIFIED']
    f=ROOT13/'tmp'/'placed.bin'
    assert digest(f)==q['fixture']
    data=np.memmap(f,mode='r',dtype='<u2').reshape(-1,180)
    assert len(data)==sum(row['counts']['supported'] for row in q['cohorts'].values())
    if quick:data=np.vstack((data[:-102400],data[-102400::79]))
    return data

def exercise(t,y):
    n=len(t);s=g.ExactGateSim(pack(t.T),n,37,840);before=s.v.copy()
    regs=[list(range(12*i,12*(i+1))) for i in range(70)]
    out,stash,_=synth(s,regs)
    equal(s,out,y.T)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    undo(s,regs,stash)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(input_sha=sha(t),output_sha=sha(y),pending_at_phase=pending)
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['sign_lane_pairs'],pending,flush=True)
    return rec

def synthetic(quick):
    rng=np.random.default_rng(763013)
    n=2 if quick else 128
    t=blank(70,n*36)
    for m in range(1,36):
        values=rng.integers(1,1<<24,(m,n),dtype=np.int32)
        values[:,0]=1;values[:,1]=4096
        t[:2*m:2,m*n:(m+1)*n]=values&4095
        t[1:2*m:2,m*n:(m+1)*n]=values>>12
    F,G=synth_word(t)
    return exercise(t.T.astype(np.uint16),np.vstack((F,G)).T.astype(np.uint16))

def main():
    check7();quick='--fast' in sys.argv
    art=synthetic(quick)
    data=fixture(quick)
    rec=exercise(data[:,:70],data[:,70:141])
    for key in ('peak_Q','forward_T','return_T','forward_ops','return_ops','pending_at_phase'):
        assert art[key]==rec[key]
    finish13('first_column',dict(physical=rec,synthetic=art,
          scope='Only the 70 q-adic tape words enter the circuit. Restores every bit and all HMR signs after a probe phase.'),
          dict(build=False,new_score=None,net_saving=None,missing=['physical acquisition of q tape','nonunit digits','terminal and original input integration']))
if __name__=='__main__':main()
