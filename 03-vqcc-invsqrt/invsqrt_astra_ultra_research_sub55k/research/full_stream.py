# SPDX-License-Identifier: Apache-2.0
"""A complete zero-END-circuit: phasing at the instant of digit production.
The #69 front and folded head are derived from the Apache-2.0 parent. Every scale
multiplexor is expanded on the three live scale parities. The saturated tail
is corrected by a 6-bit residual table on the restored input.
"""
from angle_lp import *
from core import *
from front import front_start,div1,div2
from folded import h1
from scale import saturate
from program import via,program
from build import simplify
from affine_erase import find,rewrite
from clifford import reduce_circuit
from fractions import Fraction
import kickmix as km
def cleanfit():
    data=get();e,t=base_errors(data)
    start=critical(data,e,t,78)
    W=data['Y'].astype(U)<<data['k'].astype(U)
    e+=((W-data['W'])<<28).view(I)
    d=full_fit(W,e,t,33,start)
    d['angles']=[(1<<(28+i))+8*round(b/8) for i,b in enumerate(d['mods'])]
    return d
def phase(x,tab):
    data=get()[x-1]
    y=data['Y'].astype(U);k=data['k'].astype(U)
    w=y<<k
    t=((w>>33)+data['oct'].astype(U))<<61
    for j,b in enumerate(tab):t+=((w>>j)&1)*U(b)
    return t
def ch(s,k):return (-1)**((s&k).bit_count())
def walsh(y):
    assert len(y)==8
    u=[sum(ch(s,k)*int(y[k]) for k in range(8)) for s in range(8)]
    assert all(v%8==0 for v in u)
    return [v//8 for v in u]
def plus_phase(c,taps,angle,constant=False):
    if angle%(1<<64)==0:return
    q=taps[0]
    c.xor(q,*taps[1:])
    if constant:c.x(q)
    c.zp(q,angle)
    if constant:c.x(q)
    c.xor(q,*taps[1:])
def masks(F,s):return [q for i,q in enumerate(F) if s>>i&1]
class Direct:
    def __init__(self,c,F,tab):
        self.c=c;self.F=F;self.tab=tab
        self.bias=[tab[25]]*8
        self.table=[]
        self.order=[]
        for j in range(25):
            coef=walsh(tab[j:j+8]);self.table.append(coef)
            for s in range(1,8):self.bias[s]-=coef[s]
        # Leading one, then the common negative parity terms from all digits.
        u=walsh(tab[25:33]);self.bias[0]=tab[25]
        for s in range(1,8):self.bias[s]+=-2*u[s]-tab[25]
    def scaling(self):
        c=self.c;j=len(c.ops)
        q=c.alloc()[0];c.x(q);c.zp(q,self.bias[0]);c.x(q);c.free_([q])
        for s in range(1,8):plus_phase(c,masks(self.F,s),self.bias[s])
        c.install(j,lambda:None)
    def bit(self,q,j,invert):
        self.order.append(j)
        for s,coef in enumerate(self.table[j]):plus_phase(self.c,[q]+masks(self.F,s),coef,invert)
    def tapped(self,q,j):
        i=len(self.c.ops)
        self.bit(q,j,True)
        self.c.install(i,lambda:None)
    def head(self,v,reg):
        from sparse import small
        from formulae import w24b
        c=self.c
        j=len(c.ops);M=v[::-1]
        z=c.alloc()[0]
        c.x(reg[23]);small(c,M[:5]+[reg[23]],z,'w23')
        w=c.alloc()[0]
        via(c,M[:3]+[reg[23],z],w,w24b,reg[:2])
        c.ccx(M[1],w,M[0]);c.x(M[0])
        self.bit(M[0],24,False);self.bit(w,23,False);self.bit(z,22,False)
        c.x(M[0]);c.ccx(M[1],w,M[0])
        c.x(reg[23])
        for t,b in ((w,15),(z,14)):
            c.ops.append(('HMR',t,c.owed[b]));c.free_([t])
        c.install(j,lambda:None)
        self.tapped(reg[23],21)
def rolling(c,U,v,emit):
    c.tag('BM_HEAD')
    reg=U+c.alloc(4)
    c.owed={15:c.bit(),14:c.bit()}
    src=[ONE]+v+[ONE]
    from head import init
    init(c,v,reg)
    from formulae import frame16,frame15,frame14
    def frame(p,ins,flip,debts):
        j=len(c.ops);q=reg[14]
        for w in reg[15:23]:c.cx(q,w)
        if flip:c.x(q)
        via(c,ins,q,p,reg[:3],initial_zero=False)
        for w in reg[15:23]:c.cx(q,w)
        inv=c.mirror(c.ops[j:])
        if debts:
            def undo():
                for bit in debts:c.z(q,bit)
                c.ops.extend(inv)
                for bit in debts:c.z(q,bit)
            c.install(j,undo)
    for t,spec in zip((16,15,14),(frame16,frame15,frame14)):
        frame(spec,v[::-1][:4]+[reg[23]],t==16,[c.owed[15]] if t==14 else [])
        plus(c,src,reg[t:])
    c.x(reg[23])
    frame(program('w23'),v[::-1][:5]+[reg[23]],False,list(c.owed.values()))
    c.x(reg[23])
    emit.head(v,reg)
    c.tag('BM')
    for t in range(13,-1,-1):
        row(c,reg[t+10],src,reg[t:t+10])
        emit.tapped(reg[t+9],t+7)
        if t==13:
            z=reg[23]
            def restore():
                c.x(reg[22])
                from sparse import restore_top
                restore_top(c,v[::-1][:6]+[reg[22]],z)
                c.x(reg[22]);c.x(z)
            pos=len(c.ops);m=c.hmr(z)
            def rev():
                restore();c.z(z,m)
            c.install(pos,rev)
            c.free_([z])
    c.tag('BM_TAIL')
    for j in range(1,8):
        s=reg[10-j]
        if j==2:ref=s
        low=int(j==7);win=reg[low:10-j];sub=src[j+low:]
        for w in win:c.xor(w,ONE,s)
        if j in (3,4):
            a,b=src[j-2],src[j-1]
            c.xor(s,a,ref);plus(c,[a]+sub,[b]+win,s)
            c.xor(s,a,ref);c.xor(b,s,ref)
        else:
            if j==2:c.x(s)
            plus(c,sub,win,s if j<=2 else src[j+low-1])
            if j==2:c.x(s)
        for w in win:c.xor(w,ONE,s)
        emit.tapped(win[-1],7-j)
    assert emit.order==list(range(24,-1,-1))
def small_patch(c,angle):
    """For the 63 exceptional x, restore the actual exponent from the input cheaply."""
    data=get()[:63]
    def local(y,k):
        return sum(angle[j+k] for j in range(26) if (y>>j)&1 and j+k<33)
    delta=[0]+[(local(int(y),int(k))-local(int(y),7))&MASK for y,k in zip(data['Y'],data['k'])]
    c.free=list(range(c.cap-1,21,-1));c.live=22
    c.tag('saturated_phase')
    def conj(seq):
        chain=[];q=seq[0]
        for t in seq[1:]:
            b=c.and_compute(q,t);chain.append((q,t,b));q=b
        for a,b,w in reversed(chain[:-1]):c.and_erase(a,b,w)
        return q
    def split(ctrl,j,n):
        if j<0:
            if delta[n]:c.zp(ctrl,delta[n])
            return
        y=c.and_compute(ctrl,j)
        split(y,j-1,n+(1<<j))
        c.cx(ctrl,y);split(y,j-1,n)
        c.cx(ctrl,y);c.and_erase(ctrl,j,y)
    start=len(c.ops)
    c.flip(range(6,22))
    a=conj(list(range(6,14)));b=conj(list(range(14,22)))
    h=c.and_compute(a,b)
    undo=c.mirror(c.ops[start:])
    split(h,5,0);c.ops.extend(undo)
    c.free_([a,b,h])
def assemble(tab):
    c=Tape(36);c.variant='root'
    F,d,v=front_start(c);D=div1(c,d,v);F=saturate(c,F,D,v)
    P=div2(c,D,v);U=h1(c,P)
    emitter=Direct(c,F,tab);emitter.scaling()
    rolling(c,U,v,emitter)
    undo=c.rev(c.ops)
    # No endpoint reloads the two scale flags, so no outcomes were generated
    # for them. The original fold still performs both of its own repairs.
    undo=[o for o in undo if not (o[0]=='Z' and o[2] in (c.low_debt,c.scale_debt))]
    c.ops+=undo
    pre=c.toffolis_exp();small_patch(c,tab)
    code=K.kmx_text(c,list(range(22)))
    lines=code.splitlines()
    while True:
        t=simplify(lines)
        if len(t)==len(lines):break
        lines=t
    fixes=find(lines);lines=rewrite(lines,fixes)
    lines,reductions=reduce_circuit(lines)
    return '\n'.join(lines)+'\n',dict(before_small_patch=pre,raw=c.toffolis_exp(),affine=len(fixes),reductions=reductions,peak=c.peak,order=emitter.order,
                            emitted_products=c.toffolis_exp()-len(fixes)-reductions['products_saved'])
def run():
    lp=cleanfit();ang=lp['angles']
    print('fit',lp['min_margin'],lp['bound'],flush=True)
    code,info=assemble(ang)
    s=km.Circuit(code)
    print(info,len(s),s.num_qubits,s.operation_statistics().num_z_pow(min_clifford_hierarchy_level=4),flush=True)
    xq,anc=official().validate_registers(s,official().ProblemSpecInvSqrt.for_n_p(10))
    for x in [np.arange(1,4097,dtype=I),np.random.default_rng(42).integers(1,N+1,8192)]:
        sim=km.Simulator(batch_size=len(x),debug_print=False,counting_operations=True,seed=182)
        inp=official().to_bits(x.astype(U),22);sim.clear_for_shot();sim.write_across_shots(xq,inp);sim.do(s)
        assert np.array_equal(inp,sim.read_across_shots(xq)) and not sim.read_across_shots(anc).any()
        want=phase(x,ang)
        vals=np.fromiter((official().half_turns_to_units(sim.read_shot_phase(i)) for i in range(len(x))),U,len(x))
        h=np.flatnonzero(vals!=want)
        assert not len(h),[(int(x[i]),int(vals[i]),int(want[i]),int(vals[i])-int(want[i])) for i in h[:12]]
    chk=Check()
    for x in chunks():chk.update(x,phase(x,ang))
    dest=BASE/'work/zeroroute/output';dest.mkdir(parents=True,exist_ok=True)
    s.to_file(str(dest/'invsqrt.kmb'),format='kmb')
    (dest/'invsqrt.kmx').write_bytes(code.encode())
    print('phase',chk.result(),sha(dest/'invsqrt.kmb'),flush=True)
    write('stream_all',dict(lp=lp,measured=info,phase=chk.result(),kmx_sha256=digest(code.encode()),kmb_sha256=sha(dest/'invsqrt.kmb')))
if __name__=='__main__':run()
