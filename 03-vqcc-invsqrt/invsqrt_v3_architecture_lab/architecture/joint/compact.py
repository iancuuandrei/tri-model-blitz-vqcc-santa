"""Streaming implementation with bounded scratch and explicit binary handoffs.
A packet touches its data digits and at most three carry digits. Only the
carry crosses the boundary. All other scratch is returned inside the packet.
"""
from network import *
from gates import affine,product_gate
from primitives import dirty,product
from itertools import product as combinations_of

# Available values were checked on the legal input domain. The bits for
# constant and one-bit links are counted explicitly. No guessed flags.
COUNTS=[[2],[1,2],[1,2],[1,2],[1,2,2],[2,3],[1,2,2]]

def simple(bins):
    """Fold 2*x and x+(1-x) in place, keeping a carry bin past the packet."""
    out=[]
    for i,terms in enumerate(bins):
        z=[]
        for x in terms:
            if not x:continue
            if x in z:
                z.remove(x)
                if i+1<len(bins):bins[i+1].append(x)
            elif x^1 in z:
                z.remove(x^1)
                if 1 in z:
                    z.remove(1)
                    if i+1<len(bins):bins[i+1].append(1)
                else:z.append(1)
            else:z.append(x)
        out.append(z)
    return out

def raw_gate(c,cols,tgt,carry,rev=False):
    """Emit the complete packet in one pass if its product cone fits."""
    g=Graph(c.cap)
    pending=[]
    width=len(tgt)
    for k,col in enumerate(cols):
        t=col+pending
        delta=parity(t)
        if k<width:
            if not rev:g.actions.append((tgt[k],delta))
            t=t+[var(tgt[k])^int(rev)]
        else:
            g.actions.append((carry[k-width],delta))
        if k+1<len(cols):
            _,pending=g.column(t)
    cone=g.cone([a for _,a in g.actions])
    return g,len(cone)

def inc(c,q,ctrl):
    if ctrl is None or not q:return
    if len(q)>=5 and len(c.free)<=2:
        # A borrowed word cancels after subtraction. If the addend is
        # constant, d + ~d = -1 and complementing the target flips sign.
        if ctrl==ONE:
            p=dirty(c,q,len(q))
            c.flip(q);add0(c,p,q);c.flip(p);add0(c,p,q);c.flip(p);c.flip(q)
        else:
            p=dirty(c,q+[ctrl],len(q)-1)
            add0(c,[ctrl]+p,q)
            c.flip(q[1:]);add0(c,p,q[1:]);c.flip(q[1:])
        return
    keys=[] if ctrl==ONE else [ctrl]
    for j in reversed(range(len(q))):
        args=keys+q[:j]
        product(c,args,q[j],dirty(c,args+[q[j]],max(0,len(args)-2)))

def add(c,src,tgt,undo_only):
    """Local modular addition with a clean or dirty carry bank."""
    src=list(src)
    while src and src[0] is None:src=src[1:];tgt=tgt[1:]
    if not src or not tgt:return
    f=len(c.free)
    n=len(tgt)
    if n==1:c.xor(tgt[0],src[0]);return
    l=max(0,n-2-NW.free_prefix(src,n,None))
    if n==2 or f>=2 and NW.plan(l,f)[0] is not None:
        if undo_only:
            if l==0:
                assert not NW.fwd(c,src,tgt,None)
            else:
                NW.game_add(c,src,tgt,None,{},f)
        else:plus(c,src,tgt)
        return
    if NW.cuccaro_need(src,tgt,None)<=f:
        NW.hybrid_add(c,src,tgt,None,{},f)
        return
    # Last resort when repeated source bits exhaust the clean bank.
    j=0
    while j<n:
        a=src[j]
        end=j+1
        while end<n and src[end]==a:end+=1
        if a is None:
            j=end
        elif end-j>1:
            c.flip(tgt[j:]);inc(c,tgt[j:],a);c.flip(tgt[j:])
            if end<n:inc(c,tgt[end:],a)
            j=end
        elif isinstance(a,int):
            while end<n and isinstance(src[end],int) and src[end] not in src[j:end]:
                end+=1
            if end-j>1:add0(c,src[j:end],tgt[j:])
            else:inc(c,tgt[j:],a)
            j=end
        else:
            inc(c,tgt[j:],a)
            j+=1

def stream_add(c,cols,tgt,reverse):
    """Use only the affine columns of this packet. Never construct a row word."""
    cols=cols[:len(tgt)]
    left=[list(z) for z in cols]
    while any(left):
        digits=[]
        neg=[]
        for a in left:
            bit=a.pop(0) if a else 0
            if bit<=1:digits.append(ONE if bit else None)
            else:
                wire,=indices(bit)
                if bit&1:neg.append(wire)
                digits.append(wire)
        signed=set(neg)
        c.flip(signed)
        add(c,digits,tgt,reverse)
        c.flip(signed)

def tidy(cols):
    # Within each affine operand the same control may repeat, e.g. sign
    # extension. A wire with both polarities is split into distinct lanes.
    lanes=[]
    for k,col in enumerate(cols):
        for v in col:
            for lane,polarity in lanes:
                if lane[k]:continue
                if v>1 and polarity.get(v>>1,v&1)!=v&1:continue
                break
            else:
                lane=[0]*len(cols)
                polarity={}
                lanes.append((lane,polarity))
            lane[k]=v
            if v>1:polarity[v>>1]=v&1
    return [list(z) for z in zip(*(lane for lane,_ in lanes))] if lanes else [[] for _ in cols]

def compressed(cols):
    # Replace runs of the same sign bit by their two endpoints.
    # (2^v-2^u)*s = 2^v*s + 2^u*(1-s) - 2^u. Work modulo
    # the complete packet width, including any outgoing carry.
    n=len(cols)
    yield cols
    weights={}
    bias=0
    for j,col in enumerate(cols):
        for u in col:
            if u&1:bias+=1<<j
            if u>1:
                w=u&~1
                weights[w]=weights.get(w,0)+((1-2*(u&1))<<j)
    options=[]
    for w,u in weights.items():
        lean=[]
        for invert in (False,True):
            v=(-u if invert else u)%(1<<n)
            a=[]
            for j in range(n):
                if v&1:
                    z= -1 if v&3==3 else 1
                    a.append((j,w^int((z<0)!=invert)))
                    v-=z
                v>>=1
            lean.append(a)
        if lean[0]==lean[1] or len(lean[0])<len(lean[1]):lean=lean[:1]
        elif len(lean[0])>len(lean[1]):lean=lean[1:]
        options.append(lean)
    for choice in combinations_of(*options):
        total=bias
        out=[[] for _ in cols]
        for term in choice:
            for j,v in term:
                out[j].append(v)
                total-=(v&1)<<j
        for j in range(n):
            if total>>j&1:out[j].append(1)
        if out!=cols:yield out

def packet(c,cols,tgt,carry,rev=False):
    options=[]
    for cs in compressed(cols):
        g,size=raw_gate(c,cs,tgt,carry,rev)
        local=tidy(cs)
        estimate=sum(len(local)-next(i for i,v in enumerate(lane) if v) for lane in zip(*local))
        options.append((size,estimate,g,local))
    size,_,g,_=min(options,key=lambda e:e[:2])
    if size<=len(c.free):
        g.emit(c)
        return 'xor-and'
    # Low width fallback. In the comparator, (~sum)+A returns the same
    # upper carry. Adding A modulo 2^w again restores the caller's data
    # after complementation.
    cols=min(options,key=lambda e:e[1])[3]
    if rev:c.flip(tgt)
    stream_add(c,cols,tgt+carry,rev)
    if rev:
        c.flip(tgt)
        stream_add(c,cols,tgt,True)
    return 'local'

def cube_wires(c,sig):
    low=sig[::-1]
    ctl=low[:4]+V[5:]
    for q in low[:4]:c.cx(low[4],q)
    p=np.arange(64,dtype=np.int64)
    vals=cubic((2*(p&15)+1)<<12,257+((p>>4)<<6),5,2)
    wires=c.alloc(3)
    xor_fn(c,ctl,wires[:3],vals)
    wires+=c.alloc(1)
    for q in low[:4]:c.cx(low[4],q)
    s=sig[-1]
    c.cx(sig[0],s)
    # Conditional two's complement of a nonnegative 3-bit operand.
    g=Graph(c.cap)
    val=signed(g,list(map(var,wires[:3])),var(s),4)
    g.emit(c,[(w,a^var(w) if j<3 else a) for j,(w,a) in enumerate(zip(wires,val))])
    c.cx(sig[0],s)
    return wires

def packet_row(c,i,sig,tgt):
    s=sig[-1]
    frame(c,s,tgt)
    at=len(c.ops)
    cube=cube_wires(c,sig) if i==0 else []
    uncube=c.mirror(c.ops[at:])
    data=operands(None,i,list(map(var,sig)),list(map(var,V)),list(map(var,cube)) if cube else None)
    prev=[]
    cuts=[]
    links=[]
    k=0
    def toggle_low():
        # In H0, r' = 5-2h mod 8. In the complemented frame the
        # same three low bits are (2+2C) or (5+2C), C = a*h.
        q0,q1,q2=tgt[:3]
        c.cx(s,q0)
        c.xor(q1,ONE,s,cube[0])
        c.xor(q2,s,cube[1],cube[0])
        c.ccx(s,cube[0],q2)
    def release_low():
        toggle_low()
        c.free_(tgt[:3])
        c.free=tgt[:3]+[w for w in c.free if w not in tgt[:3]]
    def return_low():
        c.reclaim(tgt[:3])
        toggle_low()
    for j,w in enumerate(GROUPS[5-i]):
        final=j+1==len(GROUPS[5-i])
        carry=[] if final else c.alloc(COUNTS[5-i][j])
        word=tgt[k:k+w]
        cols=[list(u) for u in data[k:k+w]]+[[] for _ in carry]
        for a,v in enumerate(prev):cols[a].append(var(v))
        cols=simple(cols)
        f=packet(c,cols,word,carry)
        if not final:
            cuts.append((cols,word,carry))
            links.extend(carry)
            c.handoffs.append((i,j,len(c.ops),carry,f))
        prev=carry
        k+=w
        if i==0 and j==0:release_low()
    if i==0:return_low()
    assert k==len(tgt)
    at=len(c.ops)
    debt=[c.hmr(w) for w in links]
    def restore():
        # Future carries are known zero and can serve as workspace until
        # the comparator for the corresponding packet starts.
        c.free_(links)
        for j,(cols,word,carry) in enumerate(cuts):
            c.reclaim(carry)
            packet(c,cols,word,carry,True)
            if i==0 and j==0:release_low()
        if i==0:return_low()
        for q,m in zip(links,debt):c.z(q,m)
    c.install(at,restore)
    c.free_(links)
    c.ops.extend(uncube)
    c.free_(cube)
    frame(c,s,tgt)
    c.checks.append((i,None,[],len(c.ops),tgt))

def vote(c,b,src,low,dst):
    """Add b*(src+low) mod 8. Carries do not depend on b.
    Use the source basis for MAJ/UMA with a conditional sum fan-out.
    No wire ever holds the three-bit gated operand.
    """
    x,y,z=src
    u,v,w=dst
    if len(c.free)>=2:
        # Keep MAJ in a single product wire, then erase before changing u.
        if low is not None:
            c.cx(low,x);c.cx(low,u)
        k=c.and_compute(x,u)
        if low is not None:c.cx(low,k)
        c.cx(k,y);c.cx(k,v)
        t=c.and_compute(y,v)
        c.cx(k,z);c.cx(t,z)
        c.ccx(b,z,w)
        c.cx(t,z);c.cx(k,z)
        c.and_erase(y,v,t)
        c.ccx(b,y,v)
        c.cx(k,y);c.cx(k,v)
        if low is not None:c.cx(low,k)
        c.and_erase(x,u,k)
        c.ccx(b,x,u)
        if low is not None:c.cx(low,x);c.cx(low,u)
    else:
        # One clean bit, source bit used as the other carry.
        if low is None:low=c.alloc()[0];release=True
        else:release=False
        c.cx(low,x);c.cx(low,u);c.ccx(x,u,low)
        c.cx(low,y);c.cx(low,v)
        c.ccx(y,v,low);c.cx(low,z);c.ccx(b,z,w);c.cx(low,z);c.ccx(y,v,low)
        c.ccx(b,y,v)
        c.cx(low,y);c.cx(low,v)
        c.ccx(x,u,low);c.ccx(b,x,u)
        c.cx(low,x);c.cx(low,u)
        if release:c.free_([low])

def slope_fast(c,hi,lo,subtract=False):
    # 3Z+34 mod 64 is triangular. Multiplication by three needs four
    # products, followed by linear substitution for the original inputs.
    g=Graph(c.cap)
    carry=1
    for j in range(1,6):
        x=var(lo[j-1])
        g.actions.append((lo[j],x^carry^int(j==5)))
        if j<5:carry=g.maj(x,var(lo[j]),carry)
    def digits(undo=False,g=g):
        at=len(c.ops)
        g.emit(c)
        if undo:c.ops[at:]=c.mirror(c.ops[at:])
    if subtract:digits(True)
    # Encode the increment of q in {-2,-1,0,1} as a signed magnitude.
    # Z=31 is the only exceptional cell and needs magnitude 2.
    at=len(c.ops)
    l,h=c.alloc(2)
    c.x(lo[5]);c.cx(lo[5],lo[6]);c.cx(lo[6],h)
    g=Graph(c.cap)
    x=[var(a)^var(lo[5]) for a in lo[:5]]
    ge=g.mul(x[0],var(lo[5])^1)
    ge=1^g.mul(x[1]^1,ge^1)
    ge=g.mul(x[2],ge)
    ge=1^g.mul(x[3]^1,ge^1)
    ge=g.mul(x[4],ge)
    g.emit(c,[(l,ge^1^var(h))])
    undo=c.mirror(c.ops[at:])
    for w in hi:c.xor(w,lo[5],h,None if subtract else ONE)
    plus(c,[l,h],hi)
    for w in hi:c.xor(w,lo[5],h,None if subtract else ONE)
    c.ops.extend(undo)
    c.free_([l,h])
    if not subtract:digits()

def streamed_tail(c,r,sig,small_adjust=short_adjust,initial_fn=None):
    c.tag('SLOPE')
    base=r[-6]
    c.x(base);c.free_([base])
    hx=c.alloc(2)
    lo=sig[::-1]
    bank=c.free[:]
    at=len(c.ops)
    c.flip(lo);c.x(hx[0])
    if c.cap>=42:
        slope_fast(c,V+hx,lo)
    else:
        (slope if c.cap>=38 else small_adjust)(c,V+hx,lo)
        back=c.mirror(c.ops[at:])
    M=lo[1:6]+V+hx
    r[-6]=c.alloc()[0]
    c.x(r[-6])
    tail_rows(c,M,r)
    c.tag('LOW_VOTES')
    c.xor(r[-6],ONE,M[10]);c.free_([r[-6]])
    erased=[r[i] for i in (-5,-4,-3)]
    at=len(c.ops)
    debt=[c.hmr(q) for q in erased]
    def recover_votes():
        # Add M-floor(M/2048) and the eleven signed contributions on the
        # already resident slope. High and rounding bits enter as controls.
        add0(c,M[:3],erased)
        c.flip(erased)
        add0(c,M[11:14],erased)
        # Reorder unrelated shifts by parity. No intermediate state is a
        # digit of the former serial remainder reconstruction.
        for i in list(range(0,11,2))+list(range(1,11,2)):
            s=r[9-i]
            c.x(s)
            vote(c,s,M[i:i+3],M[i-1] if i else None,erased)
            c.x(s)
        c.flip(erased)
        for q,m in zip(erased,debt):c.z(q,m)
    c.install(at,recover_votes)
    assert set(c.free)==set(bank)
    c.free=bank
    c.tag('UNSLOPE')
    if c.cap>=42:
        slope_fast(c,V+hx,lo,True)
        c.x(hx[0]);c.flip(lo)
    else:
        c.ops.extend(back)
    c.free_(hx)
    c.tag('LOW_BASE')
    def initial():
        # R_7 = -1-6*tri(w)-2*h mod 16. The LSB is one.
        # R_7>>1 = -1-3*tri(w)-h mod 8.
        if initial_fn is not None:
            initial_fn(c,erased,sig)
            return
        c.repairing=True
        tmp=c.alloc()[0]
        low_replay(c,[tmp]+erased,sig)
        c.x(tmp);c.free_([tmp])
        c.repairing=False
    c.install(len(c.ops),initial)
    c.free_(erased)
    c.x(r[16])
    c.retained=[]
    c.residual=r
    return [r[i] for i in range(-2,17)]

def build_compact(cap=46,step=packet_row):
    c,r=start(cap)
    c.handoffs=[]
    sig=front(c,r,step)
    return c,streamed_tail(c,r,sig)

if __name__=='__main__':
    cap=int(sys.argv[1]) if len(sys.argv)>1 else 46
    publish('q'+str(cap),lambda:build_compact(cap))

