"""Shared arithmetic comparator for H15 and H14 on the physical Q36 bank."""
from data import *
from shell_gate import C,G
import forest
from mid import theta
from joint_check import join

V=C.V
S=28
Y=27
B=29
def triangle(c):
    # ceil(q(q+1)/8) = 32q - sum of XORs except columns <3.
    # Dropped terms have total weight 6/8 before the ceiling.
    C.plus(c,V+[C.ONE],G[5:])
    c.flip(G)
    for row in forest.ROWS:
        edges={tuple(e) for e in row if sum(e)>=3}
        low=min(sum(e)-3 for e in edges)
        src=[None]*(15-low);at=len(c.ops)
        while edges:
            degree=[sum(i in e for e in edges) for i in range(7)]
            i=degree.index(1)
            e=next(e for e in edges if i in e);edges.remove(e)
            j=sum(e)-i
            src[sum(e)-3-low]=V[i]
            c.xor(V[i],V[j] if j<7 else C.ONE)
        undo=c.mirror(c.ops[at:])
        C.plus(c,src,G[low:])
        c.ops.extend(undo)
    c.flip(G)

def corrections():
    v=np.arange(128,dtype=np.int64);q=v+128;d=2*q+1
    Q=(q*(q+1)+7)//8
    prev1,prev2=1,0
    out=[]
    for i,shift,row in [(1,4,[3,3,3,3]),(2,2,[7,6,5,4,3,3,3,3]),(3,2,[15,15,14,15,15,16,16,17])]:
        u=-theta(i<<16,d);z=theta(-(i<<16),d)+1
        tail=np.stack([Q-(u-prev1),(z-prev2)-Q])
        nxt=np.array(row,dtype=np.int64)
        length=6 if i==3 else 7
        idx=((v% (1<<length))>>(length-(len(row).bit_length()-1)))
        r=tail-(v>>shift)-nxt[idx]
        if i==3:
            # Beyond this range the third threshold always lies outside
            # the signed input cell. Recycle the same six input bits.
            r[:,64:]=r[:,:64]
            adjust=(v>>shift)+nxt[idx]+r
            assert np.all((prev1+Q-adjust[0])[64:]>=(32*d-15)[64:])
            assert np.all((prev2+Q+adjust[1])[64:]>=(32*d+16)[64:])
        assert r.min()>=0 and r.max()<=3
        out.append((shift,nxt,length,r[:,:1<<length].ravel()))
        prev1,prev2=u,z
    return out

def vector2(c,x,y,values):
    # Share all high monomials. At depth six recycle the oldest
    # partial AND, which is not an input of the deepest one.
    W=C.W
    z=W.anf(values)
    a,b=x[:2];ab=c.and_compute(a,b)
    low=[a,b,ab]
    def broadcast(source,mask):
        for i,w in enumerate(y):
            if mask>>i&1:c.xor(w,source)
    broadcast(C.ONE,z[0])
    for i,w in enumerate(low):broadcast(w,z[i+1])
    def walk(k,s,t,path):
        base=k<<2
        broadcast(s,z[base])
        for mask,ids in W.groups(z[base+1:base+4]):
            w=low[ids[0]]
            for idx in ids[1:]:c.cx(low[idx],w)
            W.fan(c,[f for i,f in enumerate(y) if mask>>i&1],[s,w],[])
            for idx in reversed(ids[1:]):c.cx(low[idx],w)
        for i in range(t,len(x)-2):
            new=k+(1<<i)
            if not any(z[b0+u] for b0 in range(new<<2,len(z),1<<(i+3)) for u in range(4)):continue
            recycle=not c.free
            if recycle:c.and_erase(*path[0])
            w=c.and_compute(s,x[i+2])
            walk(new,w,i+1,path+[(s,x[i+2],w)])
            c.and_erase(s,x[i+2],w)
            if recycle:
                v=path[0]
                c.reclaim([v[2]]);c.and_compute(*v)
    for i,w in enumerate(x[2:]):walk(1<<i,w,i+1,[])
    c.and_erase(a,b,ab)

def small(c,x,values):
    # Emit the two varying low columns jointly. HMR uncomputation is
    # local on both sides of the addition, with all phase signs paid.
    y=c.alloc(2)
    start=len(c.ops)
    vector2(c,x,y,values)
    compute=c.ops[start:]
    i=len(c.ops)
    C.plus(c,y,G)
    inverse=c.rev(c.ops[i:])
    def erase():
        c.free_(y)
        C.W.xag(c,x,y,values,release=True,lo=2 if len(x)==8 else 3)
        c.reclaim(y)
    erase()
    def reverse():
        # A fresh set of measurement bits is needed in the second lookup.
        c.ops.extend(compute)
        c.ops.extend(inverse)
        erase()
    c.install(start,reverse)
    c.free_(y)

def circuit():
    c=C.Tape(36);c.variant='root'
    c.alloc(8)
    c.tag('SETUP')
    # The retained k=9 marker can be locally released and recomputed.
    c.and_erase(22,25,26)
    c.flip(G)
    seg=[]
    for i,(shift,coarse,length,tail) in enumerate(corrections(),1):
        c.tag('L'+str(i))
        at=len(c.ops)
        for w in G:c.xor(w,C.ONE,S)
        triangle(c)
        for w in G:c.xor(w,C.ONE,S)
        C.plus(c,V[shift:],G)
        if i==1:
            C.plus(c,[C.ONE,C.ONE],G)
        elif i==2:C.W.add_unsigned(c,V[4:7],G,coarse,3)
        else:
            C.plus(c,[C.ONE],G[5:])
            c.flip(G)
            C.W.add_unsigned(c,V[3:6],G,32-coarse,4)
            c.flip(G)
        small(c,V[:length]+[S],tail)
        ops=c.ops[at:];undo=c.rev(ops)
        seg.append((ops,undo))
    return c,seg

def block(back=False):
    c,steps=circuit()
    c.ops=c.ops[:c.tags[1][0]]
    def b1():c.xor(B,C.ONE,G[-1])
    def b2():c.xor(Y,C.ONE,G[-1]);c.cx(Y,B)
    def b3():
        # If the third signed difference wrapped, the midpoint outcome
        # forces the third branch. Otherwise its sign is already right.
        c.xor(Y,S);c.xor(G[-1],C.ONE,S)
        c.ccx(Y,G[-1],B)
        c.xor(G[-1],C.ONE,S);c.xor(Y,S);c.cx(S,B)
    if back:
        # The input is H14 at 14 and H15 at Y. Reconstruct the upper
        # input sign from S without reading a copied g value.
        c.x(G[-1])
        c.swap(B,G[-1]);c.cx(S,G[-1])
    for i,(fw,rev) in enumerate(steps,1):
        c.ops.extend(fw)
        if i==1:b1()
        elif i==2:
            if back:c.cx(Y,B)
            else:b2()
        elif i==3:b3()
    for i in (3,2,1):
        c.ops.extend(steps[i-1][1])
        if back and i==3:c.xor(Y,C.ONE,G[-1])
    c.flip(G)
    if not back:
        c.xor(G[-1],C.ONE,S)
        c.swap(B,G[-1])
    c.reclaim([26]);c.and_compute(22,25,26)
    return c

def measured(joint,back):
    """Same three increments in either schedule. Only the joint one
    crosses the H15 cut with its accumulator intact."""
    c,steps=circuit()
    c.ops=[]
    c.and_erase(22,25,26,free=False)
    if back:
        m14=c.hmr(14);m15=c.hmr(Y)
        c.flip(G[:-1]);c.cx(S,14)
    else:
        c.flip(G)
    def scan(high,low,guard=None):
        # A fresh classical namespace for every traversal, including
        # inactive measurement branches. No products stored off-register.
        off=c.nbits;c.nbits+=base
        def segment(i,r):c.ops.extend(join(steps[i-1][r],off))
        segment(1,0)
        if low:
            if back:c.x(14);c.z(14);c.x(14)
            else:c.xor(B,C.ONE,14)
        segment(2,0)
        if back:
            c.xor(Y,C.ONE,14)
            if high:c.z(Y,guard)
            if low:c.z(Y)
        else:
            if high:c.xor(Y,C.ONE,14)
            if low:c.cx(Y,B)
        if low:
            segment(3,0)
            c.cx(S,Y);c.xor(14,C.ONE,S)
            if back:
                c.cz(Y,14);c.z(S)
            else:
                c.ccx(Y,14,B);c.cx(S,B)
            c.xor(14,C.ONE,S);c.cx(S,Y)
            segment(3,1)
        if back:c.xor(Y,C.ONE,14)
        segment(2,1);segment(1,1)
    base=c.nbits
    if not back:
        if joint:scan(True,True)
        else:scan(True,False);scan(False,True)
    else:
        # m14=1 requires three comparisons. If m14=0 and m15=1,
        # just the midpoint affects the phase. Both 0 costs no replay.
        c.push_cond(m14)
        scan(joint,True,m15 if joint else None)
        c.pop_cond()
        if joint:c.ops.append(('INV',m14));c.push_cond(m14)
        c.push_cond(m15);scan(True,False);c.pop_cond()
        if joint:c.pop_cond()
    c.flip(G)
    if not back:
        c.xor(14,C.ONE,S);c.swap(B,14)
    c.reclaim([26]);c.and_compute(22,25,26)
    return c

def check(n=16384,joint=True):
    from mid import midpoint,normalized
    x=np.arange(1,n+1,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,n-512)
    k,q,d,g=normalized(x);h=midpoint(g,d)
    fw=measured(joint,False);rv=measured(joint,True)
    s=C.K.Sim(len(x),36,seed=964)
    s.set_word(G,g);s.set_word(V,q-128);s.set_word(C.F,k)
    s.set_word([26],k==9);s.set_word([28],g>=0)
    init=s.q.copy()
    s.run(fw.ops)
    want=init.copy();want[14]=(h>>14)&1;want[27]=(h>>15)&1
    assert np.array_equal(s.q,want),np.sum(s.q!=want,axis=1)
    assert not s.sign.any()
    s.run(rv.ops)
    assert np.array_equal(s.q,init),np.sum(s.q!=init,axis=1)
    assert not s.sign.any()
    print('joint',joint,'Q',fw.peak,rv.peak,'products',fw.toffolis_exp(),rv.toffolis_exp(),flush=True)
    return dict(forward=fw.toffolis_exp(),reverse=rv.toffolis_exp(),total=fw.toffolis_exp()+rv.toffolis_exp(),
                peak=max(fw.peak,rv.peak),checked=n)
if __name__=='__main__':
    save('leading.json',dict(joint=check(32768),separate=check(32768,False),
        pure=block().toffolis_exp()+block(back=True).toffolis_exp()))
