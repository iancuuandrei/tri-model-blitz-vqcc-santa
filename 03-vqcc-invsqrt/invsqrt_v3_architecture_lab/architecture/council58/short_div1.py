# SPDX-License-Identifier: Apache-2.0
"""Gate-level check of the actual m=6, F1=5 DIV1 signs against the
arithmetic reference. No assumption that the last two residual bits are
already clean. Keep them through the mirror and report their cost gap.
"""
from short_audit import *
import core
from stream import splice

def build(c=None,retire=False):
    if c is None:
        c=core.Tape(35);c.reclaim(range(22,26))
    c.tag('D1')
    r=dict(enumerate(range(16)));v=list(range(16,22));sig={}
    def replay(j,tgt):
        a=sig[j]
        def dig(k):
            if k==14-j:return core.ONE
            t=k+j-8
            return v[t] if t>=0 else sig.get(-t)
        src=[dig(k) for k in range(-5,-5+len(tgt))]
        neg=[dig(k)for k in range(-5,8-j) if k<-5+len(tgt)]
        for w in tgt:c.xor(w,core.ONE,a)
        c.flip(neg)
        if j<=16:
            x,y=dig(-7),dig(-6);flip=[dig(k)for k in (-7,-6)if k+j<8]
            c.flip(flip)
            ref=sig[7];one=core.ONE if ref in flip else None
            c.xor(a,x,ref,one)
            core.NW.game_add(c,[x]+src,[y]+tgt,a,{},len(c.free))
            c.xor(a,x,ref,one)
            c.xor(y,a,ref,one)
            c.flip(flip)
        else:core.NW.game_add(c,src,tgt,dig(-6),{},len(c.free))
        c.flip(neg)
        for w in tgt:c.xor(w,core.ONE,a)
    for j in range(1,19):
        a=sig[j]=r[16-j]
        pos={4:1,5:0,6:-2,7:-4}.get(j,max(-5,6-2*j))
        for k in range(-1,pos-1,-1):
            if k not in r:r[k]=c.alloc()[0]
        if j==6:
            c.xor(r[-1],core.ONE,sig[4],sig[5])
            c.x(r[-2])
        elif j==7:
            c.cx(sig[5],r[-3]);c.cx(sig[6],r[-4])
        elif j==8:c.xor(r[-5],core.ONE,sig[7])
        def dig(k):
            if k==14-j:return core.ONE
            t=k+j-8
            return v[t] if t>=0 else sig.get(-t)
        tgt=[r[i]for i in range(pos,16-j)]
        src=[dig(k)for k in range(pos,15-j)]+[None]
        for x in tgt:c.xor(x,core.ONE,a)
        if j in (4,5):
            # The low update at j=4 differs by an integer multiple of 2
            # across its two signs. At j=5 the only incoming digit is b4.
            neg=[dig(k)for k in range(pos,8-j)]
            cin=dig(pos-1)
            c.flip(neg+[cin])
            core.plus(c,src,tgt,cin)
            c.flip(neg+[cin])
        elif j in (6,7):
            neg=[dig(k)for k in range(pos,8-j)]
            c.flip(neg)
            if j==6:
                c.x(sig[5])
                cin=c.and_compute(a,sig[5])
                core.plus(c,src,tgt,cin)
                c.and_erase(a,sig[5],cin)
                c.x(sig[5])
            else:
                c.x(a);cin=c.and_compute(a,sig[6]);c.x(cin)
                core.plus(c,src,tgt,cin)
                c.x(cin);c.and_erase(a,sig[6],cin);c.x(a)
            c.flip(neg)
        elif j<=3:
            # One source presents s_j followed by its complement.
            src[:3]=[core.ONE,-1,-2]
            neg=[t for t in src if isinstance(t,int) and t>=0 and t in sig.values()]
            c.flip(neg)
            start=len(c.ops);blk=len(c.blocks)
            core.plus(c,src,tgt)
            def emit(slot,w):
                if slot==-2:c.x(w)
            assert c.ops[start][0]=='BBEG'
            c.ops[start+1:-1]=splice(c,c.ops[start+1:-1],{-1,-2},a,emit)
            c.blocks[blk]=splice(c,c.blocks[blk],{-1,-2},a,emit)
            c.flip(neg)
        else:
            neg=[dig(k)for k in range(pos,8-j)]
            c.flip(neg)
            if j==7:core.plus(c,src,tgt,a)
            elif j<=16:
                x,y=dig(-7),dig(-6);flip=[dig(k)for k in (-7,-6)if k+j<8]
                c.flip(flip)
                ref=sig[7];one=core.ONE if ref in flip else None
                c.xor(a,x,ref,one)
                core.plus(c,[x]+src,[y]+tgt,a)
                c.xor(a,x,ref,one)
                c.xor(y,a,ref,one)
                c.flip(flip)
            else:core.plus(c,src,tgt,dig(-6))
            c.flip(neg)
        for x in tgt:c.xor(x,core.ONE,a)
    left=[r[-5],r[-4]]
    if retire:
        start=len(c.ops)
        m0,m1=[c.hmr(t) for t in left]
        def recover():
            c.xor(r[-5],core.ONE,sig[7])
            c.cx(sig[5],r[-4]);c.ccx(sig[6],sig[7],r[-4])
            for j in range(8,19):replay(j,[r[-5],r[-4]])
            c.z(r[-5],m0);c.z(r[-4],m1)
        c.install(start,recover)
        c.free_(left);left=[]
    c.x(sig[1])
    return c,[r[i] for i in range(-3,16)],left
def verify(j,full):
    c,w,rem=build()
    rev=c.rev(c.ops);hist=np.zeros(4,np.int64);done=0
    print(c.summary(),flush=True)
    for sl in batches(N if full else 65536):
        x=np.arange(sl.start+1,sl.stop+1,dtype=np.int64)
        k,n,q,dr=FD.norm_root_full_m(x,6,small_n=SPECS[j]['small_n'])
        s1,u,w1=VFC.div1_a1_m6_exact_ext(q,dr,m=6,F1=5)
        D=E.div2_dividend_m(s1,18)
        assert not w1
        sim=core.K.Sim(len(x),35,seed=sl.start+193)
        sim.set_word(range(16),dr);sim.set_word(range(16,22),q-64)
        sim.set_word(range(22,26),k)
        initial=sim.q.copy()
        sim.run(c.ops)
        observed=sim.get_word(w,True)
        ix=np.flatnonzero(D!=observed)[:5]
        if len(ix):raise ValueError((x[ix],q[ix],dr[ix],D[ix],observed[ix]))
        assert np.array_equal(sim.get_word(rem),u&3)
        assert np.array_equal(sim.q[16:26],initial[16:26])
        hist+=np.bincount(u&3,minlength=4)
        sim.run(rev)
        assert np.array_equal(sim.q,initial) and not sim.ang.any() and not sim.sign.any()
        done+=len(x)
    doc=dict(N=done,measured=c.summary(),products=c.toffolis_exp()+c.toffolis_exp(rev),
        tail_residue_counts=hist.tolist(),output_width=19,retained_low_bits=2,
        scope='Delta, v and k supplied. All quotient bits verified. Low two bits still live until inverse, no early-release cost included.')
    print(doc,flush=True)
    if full:save('m6_%d/div1.json'%j,doc)
if __name__=='__main__':
    for j in (0,1):verify(j,'--quick' not in sys.argv)
