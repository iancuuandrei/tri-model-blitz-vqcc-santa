# SPDX-License-Identifier: Apache-2.0
"""Root working registers (U||R-, L-||V, m), n optional, and exact R5 h=1.
All coefficients are in ascending powers. The trailing monic 1 is implicit.
"""
from gates import Circuit, unary

M = list(range(840,846))
N = list(range(846,852))
DEGREES = [(k,k) for k in range(36)]

def degree_xor(c):
    # n = 35-m.  Low two bits are complemented, n>>2 = 8-(m>>2).
    # All six n wires are XOR targets. q = m2 OR m3.
    a,b,d,e,f,g = M
    q = 852
    for v,z in zip(M,N): c.cx(v,z)
    for i in (0,1,5): c.x(N[i])
    c.cx(d,N[3])
    c.cx(d,q); c.cx(e,q); c.ccx(d,e,q)
    c.cx(q,N[4])
    c.cx(q,N[5]); c.cx(f,N[5]); c.ccx(q,f,N[5])
    c.pay_and(q,d,e,True)
    c.stage('n_xor_35_minus_m')

# Public masks for two small cyclic switch networks, little-endian switch order.
# Residue r routes item i to i+r. These constants are checked without fixtures.
SWITCH = {
  5: ([(0,1),(0,2),(1,3),(0,4),(3,4),(0,1),(2,4)],
      [0,27,46,71,114]),
  7: ([(0,1),(2,3),(4,5),(0,2),(4,6),(0,4),(2,6),
       (1,5),(1,3),(0,1),(2,3),(3,5)],
      [0,63,2744,2275,2016,2393,3660]),
}
FLAGS = {5:list(range(846,850)),7:list(range(850,856))}

def rotation():
    result = []
    pos = {(i%5,i%7):i for i in range(35)}
    for p,(net,masks) in SWITCH.items():
        assert len(masks)==p and masks[0]==0
        for r,v in enumerate(masks):
            a = list(range(p))
            for k,(i,j) in enumerate(net):
                if (v>>k)&1: a[i],a[j] = a[j],a[i]
            assert a==[(i-r)%p for i in range(p)]
        for k,(i,j) in enumerate(net):
            src = [FLAGS[p][r-1] for r,h in enumerate(masks) if (h>>k)&1]
            pairs = []
            for t in range(35//p):
                u,v = (pos[i,t],pos[j,t]) if p==5 else (pos[t,i],pos[t,j])
                pairs.append((u,v))
            result.append((src,pairs))
    assert sum(len(v) for _,v in result) == 109
    return result

def rot_stage(c,back):
    for src,pairs in rotation()[::(-1 if back else 1)]:
        def use(mask):
            for i,j in pairs:
                for t in range(12):
                    c.cswap(mask,420+12*i+t,420+12*j+t)
        c.combine(src,use)
    c.stage('rotate_second_bank')

def residue_stage(c,exchange,back):
    cursor = 856
    if exchange and back: c.x(cursor)
    def visit(i,g):
        for p in (5,7):
            if i%p: c.cx(g,FLAGS[p][i%p-1])
        if exchange:
            if not back: c.cx(g,cursor)
            if i<35:
                for t in range(12*i,12*(i+1)): c.cswap(cursor,t,420+t)
            if back: c.cx(g,cursor)
    unary(c,DEGREES,M,range(857,862),visit,back)
    if exchange and not back: c.x(cursor)
    c.stage('suffix_exchange_and_residues' if exchange else 'residues')

def add3(c,back):
    # c1=m0 OR m1, c2=c1 m2, c3=c2 m3. Negating all bits on
    # either side of +3 implements -3 mod 64. Consume carries high to low.
    a,b,d,e,f,g = M
    u,v,w = range(848,851)
    if back:
        for i in M: c.x(i)
    c.cx(a,u); c.cx(b,u); c.ccx(a,b,u)
    c.ccx(u,d,v); c.ccx(v,e,w); c.ccx(w,f,g)
    c.cx(w,f); c.pay_and(w,v,e)
    c.cx(v,e); c.pay_and(v,u,d)
    c.cx(u,d); c.pay_and(u,a,b,True)
    c.x(b); c.cx(a,b); c.x(a)
    if back:
        for i in M: c.x(i)

def header(c,back):
    single,left_only = 846,847
    u,v = 848,849
    def endpoints():
        for i in M[2:]: c.x(i)
        c.ccx(M[2],M[3],u); c.ccx(M[4],M[5],v)
        c.ccx(u,v,single)
        c.pay_and(v,M[4],M[5]); c.pay_and(u,M[2],M[3])
        for i in M[2:]: c.x(i)
    def left():
        c.x(M[1]); c.ccx(single,M[1],left_only); c.x(M[1])
    def map_ends():
        # m=0 -> 63, m=35 -> 61; mixed degrees unchanged.
        for i in M: c.cx(single,i)
        c.cx(left_only,M[0]); c.cx(left_only,M[5])
    def share():
        # H[0] occupies data bit 0 only for mixed degrees.
        c.cx(0,M[0]); c.ccx(single,0,M[0])
    if not back:
        map_ends(); add3(c,False)
        c.cx(M[0],0); share()
        left(); endpoints()
    else:
        endpoints(); left()
        share(); c.cx(M[0],0)
        add3(c,True); map_ends()
    c.stage('header')

def stagger(c,back):
    single,left_only = 846,847
    if back: c.x(single)
    def visit(i,g):
        if i==35:
            c.cx(g,left_only)
        elif i:
            if not back: c.cx(g,single)
            lo,hi = max(1,24*(i-1)),24*i
            for p in (range(lo,hi) if back else range(hi-1,lo-1,-1)):
                c.cswap(single,p-1,p)
            if back: c.cx(g,single)
    # P[839] is n mod 2 including n=0. When both children are present
    # P[24m-1] is the other omitted (zero) bit. Move only that hole.
    c.x(839); c.cx(M[0],839)
    unary(c,DEGREES,M,range(848,853),visit,not back)
    if not back: c.x(single)
    c.stage('one_bit_stagger')

def order(c,back):
    # Wire positions 0..850, including the seven fixed leading header zeros.
    dest = [840,839,846,847,848,849,850]+M[:0:-1]+list(range(839))
    assert sorted(dest)==list(range(851))
    origin = list(range(851))
    perm = []
    for i,v in enumerate(dest):
        j = origin.index(v)
        if i!=j:
            perm.append((i,j))
            origin[i],origin[j] = origin[j],origin[i]
    for i,j in perm[::(-1 if back else 1)]: c.swap(i,j)
    c.stage('fixed_permutation')

def degree_only(back=False):
    c = Circuit(852)
    degree_xor(c)
    return c

def consecutive(back=False):
    # Alternative producer interface. U,L-,V,R- already consecutive,
    # ascending and uncompressed, both quantum degrees supplied.
    c = Circuit(852)
    if back:
        order(c,True)
        header(c,True)
        stagger(c,True)
        degree_xor(c)
    else:
        degree_xor(c)
        stagger(c,False)
        header(c,False)
        order(c,False)
    return c

def bridge(back=False,with_n=True):
    c = Circuit(852 if with_n else 851)
    if not back:
        if with_n: degree_xor(c)
        residue_stage(c,False,False)
        rot_stage(c,False)
        residue_stage(c,True,False)
        stagger(c,False)
        header(c,False)
        order(c,False)
    else:
        order(c,True)
        header(c,True)
        stagger(c,True)
        residue_stage(c,True,True)
        rot_stage(c,True)
        residue_stage(c,False,True)
        if with_n: degree_xor(c)
    return c

def horner(back=False,read=False):
    """Simultaneous synthetic division at X=2 in both banks.
    Optionally XOR (V(2),R(2)) to a 24-bit target at 846, without another pass.
    """
    c = Circuit(870 if read else 846)
    def step(k,g):
        if k==35:
            # F[34] belongs to R for m<35. G[34] belongs to L iff m=35.
            c.x(409); c.cx(g,409); c.cx(g,829)
            if read: c.cx(g,858)
            return
        if read:
            for j in range(12):
                c.ccx(g,420+12*k+j,846+j)
                c.ccx(g,12*k+j,858+j)
        if not k: return
        # The m=k cut starts the monic L on the left of the cut.
        c.cx(g,420+12*(k-1)+1)
        for offset in (0,420):
            h = offset+12*k
            # Multiply by 2 modulo 0x1053, using the old top bit as new bit 0.
            # Mask all twelve row updates with the SAME cut bit.
            top = h+11
            taps = [h+j-1 for j in (1,4,6)]
            for j in taps: c.cx(top,j)
            for j in range(12):
                src,dst = h+((j-1)%12),h-12+j
                c.cx(src,dst); c.ccx(g,src,dst)
            for j in taps: c.cx(top,j)
    unary(c,DEGREES,M,range(c.base,c.base+5),step,not back)
    c.stage('both_divisions_with_read' if read else 'both_divisions')
    return c

# A quantum coefficient index, 0 <= t <= 35, at wires 846..851.
# All 24 XOR-target bits at 852..875 may be dirty on entry. No extra wire.
INDEX = N
FLAG = 419

def add_address(c,back):
    # Three-bit operations: b ^= a, z ^= a, a ^= b*z produce the carry on a.
    # In the return sweeps, a ^= b*z, z ^= a, b ^= z make the sum on b.
    # Use ~((~t)+m) for subtraction. The high carry is irrelevant modulo 64.
    if back:
        for i in INDEX: c.x(i)
    for k in range(5):
        a,b,z = M[k],INDEX[k],M[k-1] if k else FLAG
        c.cx(a,b); c.cx(a,z); c.ccx(b,z,a)
    c.cx(M[5],INDEX[5]); c.cx(M[4],INDEX[5])
    for k in reversed(range(5)):
        a,b,z = M[k],INDEX[k],M[k-1] if k else FLAG
        c.ccx(b,z,a); c.cx(a,z); c.cx(z,b)
    if back:
        for i in INDEX: c.x(i)

def mask_xor(c,controls):
    # XOR a conjunction of signed literals to FLAG. Borrow up to five bits at
    # F[0], for which NO zero promise is available. The two sweeps differ at
    # the bottom product, so all initial dirty terms cancel.
    s = [w for w,_ in controls]
    assert 3<=len(s)<=7 and FLAG not in s and min(s)>=839
    for w,b in controls:
        if not b: c.x(w)
    last = len(s)-3
    for first in (1,0):
        stairs = [(s[0],s[1],0)]+[(s[k+1],k-1,k) for k in range(1,last+1)]
        for op in stairs[first:]: c.ccx(*op)
        c.ccx(s[-1],last,FLAG)
        for op in reversed(stairs[first:]): c.ccx(*op)
    for w,b in controls:
        if not b: c.x(w)

def expose_known_bit(c):
    # At m=35, F[34] is U[34], so its high bit is unrestricted. In this
    # branch G[34] is L[34] whose high bit is known zero. m5*m1*m0 is
    # exactly [m=35] on 0..35. Swap the two bits on that branch only.
    c.cx(419,839)
    mask_xor(c,[(M[5],1),(M[1],1),(M[0],1),(839,1)])
    c.cx(419,839)

def quantum_read(back=False):
    """XOR (V_t,R_t) including absent, monic and out-of-range, keep m and t."""
    c = Circuit(876)
    expose_known_bit(c)
    c.x(FLAG); c.cx(M[0],FLAG)
    add_address(c,False)
    c.stage('index_plus_m')
    gray = [j^(j>>1) for j in range(32)]
    groups = [gray[:8],gray[8:],[32,33,35,34]]
    step = -1 if back else 1
    for group in groups[::step]:
        low = max(group)<8
        if low: c.cx(M[5],M[4])
        group = group[::step]
        def toggle(j,omit=0):
            lit = [(w,(j>>k)&1) for k,w in enumerate(INDEX) if not (omit>>k)&1]
            if low: lit.append((M[4],0))
            mask_xor(c,lit)
        toggle(group[0])
        for pos,j in enumerate(group):
            if pos:
                delta = j^group[pos-1]
                assert delta.bit_count()==1
                toggle(j,delta)
            if j==35:
                c.cx(FLAG,864)
                continue
            for b in range(12):
                c.ccx(FLAG,420+12*j+b,852+b)
                src = 12*j+b
                if src==FLAG:
                    c.cx(FLAG,864+b); c.ccx(FLAG,M[0],864+b)
                else:
                    c.ccx(FLAG,src,864+b)
        toggle(group[-1])
        if low: c.cx(M[5],M[4])
        c.stage('j_%02d_%02d'%(min(group),max(group)))
    add_address(c,True)
    c.x(FLAG); c.cx(M[0],FLAG)
    expose_known_bit(c)
    c.stage('restore_index')
    return c


