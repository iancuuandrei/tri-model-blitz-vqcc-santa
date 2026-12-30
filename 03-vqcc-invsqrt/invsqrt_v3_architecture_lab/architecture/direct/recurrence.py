"""Compact 36-wire emitter of the nonlinear prefix and fixed-slope suffix."""
from design import *
from primitives import Tape,K,ONE,NW,plus,add0,dirty,product,lookup
from support import xor_fn,add_unsigned,plus_one
from core import row
from pair import second_stage
from functools import lru_cache

V=list(range(15,22));F=list(range(22,26))
chosen=json.loads((HERE/'chosen.json').read_text())
KW=chosen['kw']
def early(i):
    depth=5-i
    code=np.arange(1<<(depth+1),dtype=np.int64)
    # Bits 0..depth-1 are the earlier signs, newest first. 1 means subtract
    # a digit from S. The next sign is the most significant index bit.
    m=(1<<depth)-1-2*(code% (1<<depth))
    a=1-2*(code>>depth)
    val=3*(4*m+a) if i>=0 else 3*m+a
    return val
def cubic_inputs():
    code=np.arange(256,dtype=np.int64)
    z=63-(code&63)
    s=(2*z-63)<<12
    d=257+((code>>6)<<6)
    return 2*cubic(s,d,5,2)
def signed_add(c,src,tgt,tab):
    # Table of signed subcolumns. Embed the sign as an offset in a single
    # higher column, with a matching correction, never a full sign extension.
    assert len(tab)==1<<len(src)
    if not tgt:return
    q=max(0,int(-min(tab))-1).bit_length() if min(tab)<0 else None
    if q is not None and q>=len(tgt):
        add_unsigned(c,src,tgt,tab% (1<<len(tgt)),min(3,len(c.free)))
        return
    bias=(1<<q) if q is not None else 0
    add_unsigned(c,src,tgt,tab+bias,min(3,len(c.free)))
    if q is not None:
        c.flip(tgt[q:]);plus_one(c,tgt[q:]);c.flip(tgt[q:])

def frame(c,s,tgt):
    for w in tgt:c.xor(w,ONE,s)
def frontstep(c,i,r,sig):
    s=r[i+11]
    high=[r[t] for t in range(i,i+11)]
    div=[ONE]+V+[ONE]
    if NW.plan(len(high)-2,len(c.free))[0] is not None:
        row(c,s,div,high)
    else:
        frame(c,s,high)
        a=c.alloc()[0];c.x(a)
        # No alias at the adder input.
        pad=c.alloc()[0];c.x(pad)
        from primitives import add_mod
        add_mod(c,[a]+V+[pad],high)
        c.x(pad);c.free_([pad]);c.x(a);c.free_([a])
        frame(c,s,high)
    low=max(2*i-6,-6)
    for t in range(-1,max(-7,low-1),-1):
        if t>=low and t not in r:r[t]=c.alloc()[0]
    target=[r[t]for t in range(low,i+11)]
    src=sig[::-1]+[s]
    val=early(i)
    frame(c,s,target)
    signed_add(c,src,target,val)
    frame(c,s,target)
    if i==0:
        tab=cubic_inputs()
        c.flip(target[1:])
        signed_add(c,[s]+sig[::-1]+V[5:],target[1:],tab//2)
        c.flip(target[1:])
    sig.append(s)

def adjust(c,hi,lo):
    # lo=prefix Z, little endian, hi=q. Replace the joint word by
    # 2*d_star+(Z mod 2) = 64q+3Z-158 and keep Z6 for inversion.
    # The seven-bit prefix is in [31,95] on the promised input domain.
    z=np.arange(128,dtype=np.int64)
    t=c.alloc()[0]
    for threshold,positive in [(32,False),(53,False),(74,True)]:
        at=len(c.ops)
        if threshold==32:
            c.x(lo[5]);c.x(lo[6]);c.ccx(lo[5],lo[6],t);c.x(lo[6]);c.x(lo[5])
        elif threshold==53:
            # Z < 53 on [31,95]. Use all 7 bits to keep the extension exact.
            xor_fn(c,lo,[t],(z<53).astype(int))
        else:
            xor_fn(c,lo,[t],(z>=74).astype(int))
        undo=c.mirror(c.ops[at:])
        # y += t, with a borrowed word. Subtract the same word afterwards.
        pad=dirty(c,[t]+hi,len(hi))
        if not positive:c.flip(hi)
        NW.cuccaro_add(c,pad,hi,t,{})
        c.flip(hi);add0(c,pad,hi);c.flip(hi)
        if not positive:c.flip(hi)
        c.ops.extend(undo)
    c.free_([t])
    for j in range(5,0,-1):
        zs=np.arange(1<<j,dtype=np.int64)
        xor_fn(c,lo[:j],[lo[j]],((3*zs+34)>>j)&1)

def div1(c,stepper=frontstep,recode=adjust,lowbits=None,keep=False):
    r=dict(enumerate(range(15)))
    c.tag('EXTEND')
    for j in (15,16):
        r[j]=c.alloc()[0];c.cx(14,r[j])
    sig=[]
    for i in range(5,-2,-1):
        c.tag('H'+str(i))
        stepper(c,i,r,sig)
    c.residual=dict(r)
    # H_0 is odd. H_(-1) is even, so the bottom digit is known.
    low=r[-6];c.x(low);c.free_([low])
    c.tag('SLOPE')
    hx=c.alloc(2)
    lo=sig[::-1]
    bank=c.free[:]
    start=len(c.ops)
    c.flip(lo);c.x(hx[0])
    recode(c,V+hx,lo)
    undo=c.mirror(c.ops[start:])
    slope=lo[:6]+V+hx
    r[-6]=c.alloc()[0]
    c.x(r[-6])
    assert len(c.free)==c.cap-36
    c.tag('TAIL')
    for i in range(-2,-13,-1):
        a=-2-i;sg=r[i+11];tgt=[r[j]for j in range(-6,i+11)]
        src=slope[1+a:]
        assert len(src)==len(tgt)-1
        frame(c,sg,tgt)
        if len(c.free)>=2 and NW.plan(len(tgt)-2,len(c.free))[0] is not None:
            plus(c,src,tgt,slope[a] if a else None)
        elif a==0:add0(c,src,tgt)
        else:NW.cuccaro_add(c,src,tgt,slope[a],{})
        frame(c,sg,tgt)
    c.tag('UNSLOPE')
    # XOR of all last-place addends telescopes to slope bit 11.
    c.xor(r[-6],ONE,slope[11]);c.free_([r[-6]])
    assert set(c.free)==set(bank)
    c.free=bank
    c.ops.extend(undo);c.free_(hx)
    c.tag('LOW_RETURN')
    erased=[r[i] for i in (-5,-4,-3)]
    if keep:
        c.retained=erased
        c.x(r[16])
        return [r[i] for i in range(-2,17)]
    at=len(c.ops);debt=[c.hmr(w)for w in erased]
    def repair():
        # Lower columns of the quadratic updates, coarse cubic and tail.
        # The first four updates have zero in all these places.
        c.repairing=True
        tmp=r[-6];c.reclaim([tmp]);w=[tmp]+erased
        if lowbits:lowbits(c,w,sig)
        for i in (() if lowbits else (1,0,-1)):
            s=r[i+11]
            target=w[max(2*i,0):]
            verts=sig[:5-i][::-1]+[s]
            frame(c,s,target)
            add_unsigned(c,verts,target,early(i)%(1<<len(target)),min(len(c.free),len(target)))
            frame(c,s,target)
            if i==0:
                c.flip(w[1:])
                add_unsigned(c,sig[:6][::-1]+V[5:],w[1:],(cubic_inputs()//2)%8,min(3,len(c.free)))
                c.flip(w[1:])
        c.x(tmp);c.free_([tmp]);c.reclaim(hx)
        start=len(c.ops);c.flip(lo);c.x(hx[0]);recode(c,V+hx,lo)
        back=c.mirror(c.ops[start:])
        c.reclaim([tmp]);c.x(tmp)
        for i in range(-2,-13,-1):
            a=-2-i;sg=r[i+11]
            frame(c,sg,w)
            src=slope[1+a:][:4]
            if a==0:add0(c,src,w)
            else:NW.cuccaro_add(c,src,w,slope[a],{})
            frame(c,sg,w)
        c.xor(tmp,ONE,slope[11]);c.free_([tmp]);c.ops.extend(back);c.free_(hx)
        for w,m in zip(erased,debt):c.z(w,m)
        c.repairing=False
    c.install(at,repair)
    c.free_(erased);c.x(r[16])
    return [r[i] for i in range(-2,17)]

def build_first():
    c=Tape(36);c.variant='root'
    c.tag('RELEASE')
    c.alloc(4);c.rare=c.alloc()[0]
    at=len(c.ops);c.and_erase(22,25,c.rare);c.install(at,lambda:None)
    D=div1(c)
    return c,D
def probe(size=2048):
    c,D=build_first()
    print(c.summary(),c.toffolis_exp(),c.toffolis_exp(c.rev(c.ops)),flush=True)
    x=np.arange(1,size+1,dtype=np.int64)
    x[256:]=np.random.default_rng(42).integers(257,N+1,size-256)
    k,n,q,d,g=inputx(x)
    want,t,rows=solve(g,d,record=True,**KW)
    s=K.Sim(len(x),36);s.set_word(range(15),g);s.set_word(V,q);s.set_word(F,k)
    init=s.q.copy();s.set_word([c.rare],k==9)
    marks=c.tags+[(len(c.ops),'',0)]
    for (a,key,_),(b,_,_) in zip(marks,marks[1:]):
        s.run(c.ops[a:b])
        if key.startswith('H'):
            j=int(key[1:])
            actual=s.q[D[13+j]]
            assert np.array_equal(actual,rows[5-j][1]<0),key
    got=s.get_word(D,True);idx=np.flatnonzero(got!=want)
    print('forward',len(idx),[(int(x[i]),int(got[i]),int(want[i]))for i in idx[:5]],flush=True)
    assert not len(idx) and not s.q[c.free].any()
    s.run(c.rev(c.ops))
    print('return errors',int((s.q!=init).sum()),int(s.sign.sum()),flush=True)
    assert not (s.q!=init).any() and not s.sign.any()
if __name__=='__main__':probe()

