"""One fixed slope for 11 steps. Use sign/magnitude for the small adjustment."""
from lean import *

def slope(c,hi,lo):
    # Signed correction to q: -2 (Z=31), -1 (32..52), 0 (53..73), +1 (74..95).
    # Subtract 32 from Z in the two high bits. Fold u and 63-u together.
    l,h=c.alloc(2)
    at=len(c.ops)
    c.x(lo[5]);c.cx(lo[5],lo[6])
    c.cx(lo[6],h)
    for j in range(5):c.cx(lo[5],lo[j])
    # z=31 has u=-1, signed-negative high digit h. On the other cells:
    # magnitude one iff w<21 or (w==21 and u>=32).
    v=np.arange(64,dtype=np.int64)
    x=v&31
    xor_fn(c,lo[:6],[l],((x<21)|((x==21)&(v>=32))).astype(np.int64))
    c.cx(h,l)
    for j in range(5):c.cx(lo[5],lo[j])
    undo=c.mirror(c.ops[at:])
    # Sign reversal on the lower half plus the (-1) exceptional cell.
    for w in hi:c.xor(w,ONE,lo[5],h)
    pad=dirty(c,[l,h]+hi,7)
    NW.hybrid_add(c,[l,h]+pad,hi,None,{},len(c.free))
    c.flip(hi[2:]);NW.hybrid_add(c,pad,hi[2:],None,{},len(c.free));c.flip(hi[2:])
    for w in hi:c.xor(w,ONE,lo[5],h)
    c.ops.extend(undo);c.free_([l,h])
    # Modular multiplication by 3 (odd) plus constant 34, triangular in bits.
    for j in range(5,0,-1):
        zs=np.arange(1<<j,dtype=np.int64)
        xor_fn(c,lo[:j],[lo[j]],((3*zs+34)>>j)&1)

def wider(cap=41):
    c=Tape(cap);c.variant='root'
    c.tag('RELEASE')
    c.alloc(4);c.rare=c.alloc()[0]
    at=len(c.ops);c.and_erase(22,25,c.rare);c.install(at,lambda:None)
    D=div1(c,step,slope,low_replay,keep=True)
    return c,D
if __name__=='__main__':
    cap=int(sys.argv[1]) if len(sys.argv)>1 else 41
    run('q'+str(cap),lambda:wider(cap))

