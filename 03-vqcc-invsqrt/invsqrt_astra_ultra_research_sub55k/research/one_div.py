# SPDX-License-Identifier: Apache-2.0
"""Full single-pole, single-division Kickmix circuits, including both shifts and cleanup.
Uses unmodified Apache-2.0 #69 arithmetic primitives. No reference circuit is read.
"""
from taper import *
sys.path.insert(0,str(BASE/'r69'))
from core import Tape,K,ONE,plus,row
from collections import Counter
import kickmix as km
def shift(c,q,d,s):
    # Upper d wires are zero when s is true. Descending order is essential.
    for i in reversed(range(len(q)-d)): c.cswap(s,q[i],q[i+d])
def normalize(c):
    q=list(range(22));k=c.alloc(4)
    for i in (3,2,1,0):
        d=2<<i
        ls=q[-d:]
        c.flip(ls)
        chain=[ls[0]]
        for x in ls[1:-1]:chain.append(c.and_compute(chain[-1],x))
        c.ccx(chain[-1],ls[-1],k[i])
        for x in reversed(ls[1:-1]):
            z=chain.pop()
            c.and_erase(chain[-1],x,z)
        c.flip(ls)
        shift(c,q,d,k[i])
    b=c.alloc()[0];c.cx(q[21],b)
    c.x(b);shift(c,q,1,b);c.x(b)
    return q,k,b

def lookup(c,addr,wires,values):
    # Depth-first unary iteration. Sibling selectors differ by the parent.
    def visit(ctrl,j,ix):
        if j<0:
            val=values[ix]
            for i,q in enumerate(wires):
                if val>>i&1:c.cx(ctrl,q)
            return
        y=c.and_compute(ctrl,addr[j])
        visit(y,j-1,ix+(1<<j))
        c.cx(ctrl,y)
        visit(y,j-1,ix)
        c.cx(ctrl,y)
        c.and_erase(ctrl,addr[j],y)
    start=len(c.ops)
    visit(addr[-1],len(addr)-2,len(values)//2)
    c.x(addr[-1]);visit(addr[-1],len(addr)-2,0);c.x(addr[-1])
    # Measurement-based table unload at the *end*. All data targets were
    # zero at entry, and the address is restored there by the inverse divide.
    def undo():
        marks=[c.hmr(w) for w in wires]
        c.free_(wires)
        def decode(xs):
            # Disjoint one-hot selectors, one extension product per old wire.
            bit=c.alloc()[0];c.x(bit)
            a=[bit]
            for x in xs:
                b=[]
                for q in a:
                    r=c.and_compute(x,q)
                    c.cx(r,q)
                    b.append(r)
                a=a+b
            return a
        mid=len(addr)//2
        n=len(c.ops)
        a=decode(addr[:mid]);b=decode(addr[mid:])
        cl=c.mirror(c.ops[n:])
        for j,v in enumerate(values):
            for i,m in enumerate(marks):
                if v>>i&1:c.cz(a[j%len(a)],b[j//len(a)],m)
        c.ops.extend(cl)
        c.free_(a+b)
        c.reclaim(wires)
    c.install(start,undo)

def field(c,F,k,y):
    # Append scaled high positions. The bit for one whole turn is immaterial.
    tmp=c.alloc(10)
    z=y+tmp
    for i in range(4):shift(c,z[:len(y)+(1<<(i+1))-1 if i<3 else len(z)],1<<i,k[i])
    return z
def kick(c,F,z):
    for j,w in enumerate(z[:F+10]):
        c.zp(w,1<<(54-F+j))
def assemble(p=7,F=25,g=18,u=1,mode='minimax',full=False):
    tab=tables(p,F,g,u,mode)
    low=22-p-u
    assert (tab[:,2]% (1<<low)==0).all()
    # a0 has F−1 bits, denominator w=23. quotient sign cells replace the top F
    # numerator bits. No second dividend or quotient register.
    width=F+23-g
    cap=27+(23-low)+width+(F-1)+(26 if full else 11)
    c=Tape(cap);c.tag('input_shift')
    q,k,b=normalize(c)
    c.tag('QROM')
    address=q[22-p:21]+[b]
    dtop=c.alloc(23-low)
    rem=c.alloc(width)
    A=c.alloc(F-1)
    vals=[]
    for a,B,d in tab.tolist():
        assert a.bit_length()<=len(A) and B.bit_length()<=len(rem) and d.bit_length()<=23
        vals.append((a<<(len(rem)+len(dtop)))|(B<<len(dtop))|(d>>low))
    lookup(c,address,dtop+rem+A,vals)
    c.tag('denominator')
    if u:plus(c,q[low:22-p],dtop)
    d=q[:low]+dtop
    assert len(d)==23
    c.tag('division')
    # Each sign selects an addition when negative, a subtraction otherwise.
    # Bit F-1 starts with unconditional subtraction. Low-end taper is explicit.
    last=None
    for i in reversed(range(F)):
        a=max(g-i,0);h=max(i-g,0)
        tgt=rem[h:24+i-g]
        assert len(tgt)==24-a and len(d[a:])+1==len(tgt)
        row(c,last,d[a:],tgt,d[a-1] if a else None)
        last=tgt[-1]
    y=rem[23-g:]
    assert len(y)==F
    c.flip(y)
    c.tag('offset')
    y=y+c.alloc(1)
    plus(c,A,y)
    c.tag('phase_shift')
    z=field(c,F,k,y)
    undo=c.rev(c.ops)
    stages=[]
    for (i,key,n),(j,_,_) in zip(c.tags,c.tags[1:]+[(len(c.ops),'',0)]):
        sub=c.ops[i:j]
        stages.append(dict(stage=key,entry=n,peak=c.stage_peaks[key],forward=c.toffolis_exp(sub),reverse=c.toffolis_exp(c.rev(sub))))
    kick(c,F,z)
    c.ops.extend(undo)
    assert c.toffolis_exp()==sum(t['forward']+t['reverse'] for t in stages)
    code=K.kmx_text(c,list(range(22)))
    cc=km.Circuit(code)
    assert cc.num_qubits==c.peak
    return code,dict(Q=c.peak,max_width=cap,products=c.toffolis_exp(),stages=stages,rows=c.rows,
                     static_products=cc.operation_statistics().num_toffoli_like,ops=len(cc),
                     table_sha256=digest(tab.tobytes()),kmx_sha256=digest(code.encode('ascii')))
def run(p,F,g,u,mode,full=False):
    tab=tables(p,F,g,u,mode)
    code,info=assemble(p,F,g,u,mode,full)
    label=f'single_{mode}_{1<<p}_F{F}_g{g}_u{u}'+('_wide' if full else '')
    print(label,info['Q'],info['products'],info['stages'],flush=True)
    s=km.Circuit(code)
    expected=lambda x:emit_phase(tab,x,p,F,g,True)
    # Check all single-bit probes, branch boundaries and a deterministic sample before full simulation.
    small=np.unique(np.r_[np.arange(1,2050),[4**i+j for i in range(1,11) for j in (-1,0,1)],np.random.default_rng(42).integers(1,N+1,6144)])
    xq,anc=official().validate_registers(s,official().ProblemSpecInvSqrt.for_n_p(10))
    sim=km.Simulator(batch_size=len(small),debug_print=False,counting_operations=True,seed=182)
    inp=official().to_bits(small.astype(U),22);sim.clear_for_shot();sim.write_across_shots(xq,inp);sim.do(s)
    assert np.array_equal(inp,sim.read_across_shots(xq)) and not sim.read_across_shots(anc).any()
    want=expected(small)
    vals=np.fromiter((official().half_turns_to_units(sim.read_shot_phase(i)) for i in range(len(small))),U,len(small))
    k=np.flatnonzero(vals!=want)
    assert not len(k),[(int(small[i]),int(vals[i]),int(want[i])) for i in k[:12]]
    d=native(s,expected=expected)
    print(label,d,flush=True)
    assert d['status']=='PASS' and d['rotations']==F+7 and d['direct_T']==1
    write(label,dict(scheme=[p,F,g,u,mode,full],measured=d,emitter=info,analytical_score=info['Q']*(info['products']+d['rotation_eq']+.25)))
if __name__=='__main__':
    if len(sys.argv)>1:run(*map(int,sys.argv[1:5]),sys.argv[5],len(sys.argv)>6)
    else:
        for a in ((7,25,18,1,'minimax'),(6,26,16,4,'minimax'),(7,25,18,2,'pade'),(8,25,18,0,'pade')):run(*a)
