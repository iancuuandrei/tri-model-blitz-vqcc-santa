"""Arithmetic instead of threshold ROMs for the seven nonlinear decisions."""
from recurrence import *
from primitives import add_mod
from close import run
from itertools import combinations

def wide_add(c,src,tgt,carry=None):
    """Signed add, using borrowed high digits when the clean bank is too small."""
    a=list(src)
    if not tgt:return
    if len(c.free)>=2 and NW.plan(len(tgt)-2,len(c.free))[0] is not None:
        plus(c,(a+[a[-1]]*len(tgt))[:len(tgt)],tgt,carry)
        return
    n=len(a)
    aux=dirty(c,a+tgt+[carry],len(tgt)-n)
    NW.cuccaro_add(c,a+aux,tgt,carry,{})
    c.flip(tgt[n:]);NW.cuccaro_add(c,aux,tgt[n:],a[-1],{});c.flip(tgt[n:])

def folded_cube(c,sigs,tgt):
    # S*8 is an odd integer between -33 and 33. At the two end cells,
    # reflecting the fifth magnitude digit into the lower four clamps at 15.
    xs=sigs[::-1];sg=xs[-1];bits=xs[:4]
    # The five magnitude digits are the negative decisions XOR ~sg.
    # After the saturation fold the shared sign cancels.
    for q in bits:c.cx(xs[4],q)
    p=np.arange(64,dtype=np.int64)
    mag=(p&15)
    vals=cubic((2*mag+1)<<12,257+((p>>4)<<6),5,2)
    frame(c,sg,tgt)
    limit=3 if len(c.free)>=6 else 1
    add_unsigned(c,bits+V[5:],tgt,vals,limit)
    frame(c,sg,tgt)
    for q in bits:c.cx(xs[4],q)

def step(c,i,r,sig):
    s=r[i+11];h=5-i
    high=[r[t] for t in range(i,i+11)]
    div=[ONE]+V+[ONE]
    if NW.plan(len(high)-2,len(c.free))[0] is not None:
        row(c,s,div,high)
    else:
        frame(c,s,high)
        a,p=c.alloc(2);c.x(a);c.x(p)
        add_mod(c,[a]+V+[p],high)
        c.x(p);c.x(a);c.free_([a,p])
        frame(c,s,high)
    low=max(2*i-6,-6)
    for j in range(-1,low-1,-1):
        if j not in r:r[j]=c.alloc()[0]
    target=[r[t]for t in range(low,i+11)]
    if not sig:
        # The first secondary term is the constant 3.
        c.flip(target);plus(c,[ONE,ONE],target);c.flip(target)
    else:
        # Z is the signed decision prefix with its leading bit complemented.
        # m=2Z+1. The curve increments are obtained as two shifts, preserving
        # only the natural signs. No lookup of a squared prefix.
        z=sig[::-1]
        c.flip(z[:-1])
        if i>=0:
            # 12m+3*sign = (8m+3*sign)+4m. Low word 11 or 5.
            frame(c,s,target)
            if NW.plan(len(target)-2,len(c.free)-1)[0] is not None:
                # 11 = 1011, 5 = 0101. Digits 1 and 3 equal ~s.
                c.x(s)
                t=c.alloc()[0];c.xor(t,ONE,s)
                src=[ONE,s,t,s]+z
                wide_add(c,src,target)
                c.xor(t,ONE,s);c.free_([t]);c.x(s)
            else:add_direct(c,z,s,target)
            wide_add(c,[ONE]+z,target[2:])
            frame(c,s,target)
        else:
            # (3m+sign)/2 = (2Z+1)+(Z+1-s).
            frame(c,s,target[1:])
            wide_add(c,[ONE]+z,target[1:])
            c.x(s);wide_add(c,z,target[1:],s);c.x(s)
            frame(c,s,target[1:])
        c.flip(z[:-1])
    sig.append(s)
    if i==0:folded_cube(c,sig,target[1:])

def add_direct(c,z,s,target):
    # Sparse small correction 11-6s, plus the signed high part 16Z.
    wide_add(c,z,target[4:])
    tab=np.array([11,5])
    add_unsigned(c,[s],target,tab,min(2,len(c.free)))

def low_replay(c,tgt,sig):
    # Low 4 columns of the three active quadratic increments. All are
    # determined by the four final decisions (the other bits are shifted out).
    v=np.arange(16,dtype=np.int64)
    value=np.zeros_like(v)
    for i in [1,0,-1]:
        a=1-2*((v>>(i+1))&1)
        m=-1-2*(v>>(i+2))
        value-= (3*(4*m*a+1)<<(2*i)) if i>=0 else 3*m*a+1
    assert (value%2==1).all()
    # Before the injection the residue is odd. The cube enters at column 1.
    c.x(tgt[0]);xor_fn(c,sig[-4:][::-1],tgt[1:],(value%16)>>1)
    folded_cube(c,sig[:6],tgt[1:])

def short_adjust(c,hi,lo):
    # delta = [Z>=74]-[Z<53]-[Z<32]. For Z>=64, Z never exceeds 95.
    # Compute threshold controls directly on this interval.
    x=c.alloc()[0]
    for threshold in (32,53,74):
        at=len(c.ops)
        if threshold==32:
            c.x(lo[5]);c.x(lo[6]);c.ccx(lo[5],lo[6],x);c.x(lo[6]);c.x(lo[5])
        elif threshold==53:
            # Z<53 iff ~Z6 AND ~(Z5 Z4 (Z3 OR Z2 (Z1 OR Z0))).
            # Use disjoint cubes to avoid product workspace.
            c.x(lo[6]);c.cx(lo[6],x)
            terms=[(6,5,4,3),(6,5,4,3,2,1),(6,5,4,3,2,1,0)]
            bank=dirty(c,lo+[x],6)
            for j,inds in enumerate(terms):
                if j==1:c.x(lo[3])
                if j==2:c.x(lo[1])
                product(c,[lo[i] for i in inds],x,bank)
            c.x(lo[1]);c.x(lo[3]);c.x(lo[6])
        else:
            bank=dirty(c,lo+[x],5)
            c.ccx(lo[6],lo[4],x);c.x(lo[4])
            product(c,[lo[6],lo[4],lo[3],lo[2]],x,bank)
            c.x(lo[2]);product(c,[lo[6],lo[4],lo[3],lo[2],lo[1]],x,bank)
            c.x(lo[2]);c.x(lo[4])
        undo=c.mirror(c.ops[at:])
        pad=dirty(c,[x]+hi,len(hi))
        if threshold!=74:c.flip(hi)
        NW.cuccaro_add(c,pad,hi,x,{})
        c.flip(hi);add0(c,pad,hi);c.flip(hi)
        if threshold!=74:c.flip(hi)
        c.ops.extend(undo)
    c.free_([x])
    for j in range(5,0,-1):
        zs=np.arange(1<<j,dtype=np.int64)
        xor_fn(c,lo[:j],[lo[j]],((3*zs+34)>>j)&1)

def first():
    c=Tape(36);c.variant='root'
    c.tag('RELEASE')
    c.alloc(4);c.rare=c.alloc()[0]
    at=len(c.ops);c.and_erase(22,25,c.rare);c.install(at,lambda:None)
    D=div1(c,step,short_adjust,low_replay)
    return c,D
if __name__=='__main__':run('lean',first)

