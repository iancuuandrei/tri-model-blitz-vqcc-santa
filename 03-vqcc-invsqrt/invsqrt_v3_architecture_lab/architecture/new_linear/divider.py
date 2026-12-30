"""Reversible 19-bit first quotient, using fusion36's unmodified row compiler."""
from screen import *
from core import row, Tape, ONE, K, NW
def make(f,cap=36,rare=True):
    c=Tape(cap)
    c.tag('DIV1' if rare else 'DIV1_LINEAR')
    c.alloc(4)
    c.rare=c.alloc()[0]
    # NORM's five live records are reserved above. On the adjoint, FOLD_K
    # has consumed rare, so the control assembler may spend its clean slot.
    top=c.alloc()[0];c.cx(14,top)
    r=dict(enumerate(range(15)));r[15]=top
    div=[ONE]+list(range(15,22))+[ONE]
    for i in range(5,-13,-1):
        if -f<=i<0: r[i]=c.alloc()[0]
        lo=max(i,-f);j=lo-i
        win=[r[t] for t in range(lo,i+10)]
        row(c,r[i+10],div[j:],win,div[j-1] if j else None)
    # The low residual contains f-3 bits. Measure before the next stage.
    c.tag('DIV1_RESIDUAL')
    at=len(c.ops)
    erased=[r[i] for i in range(-f,-3)]
    hm=[c.hmr(w) for w in erased]
    def restore():
        for i in range(-4,-13,-1):
            lo=max(i,-f)
            win=[r[t] for t in range(lo,-3)]
            if not win: continue
            j=lo-i;s=r[i+10]
            for w in win: c.xor(w,ONE,s)
            src=div[j:][:len(win)]
            NW.game_add(c,src,win,div[j-1] if j else None,{},len(c.free)) if len(win)>2 else NW.fwd(c,src,win,div[j-1] if j else None)
            for w in win: c.xor(w,ONE,s)
        for w,m in zip(erased,hm):c.z(w,m)
    c.install(at,restore)
    c.free_(erased)
    c.x(top)
    D=[r[t] for t in range(-3,16)]
    return c,D
def simulate(c,D,f,x):
    k,n,q,d,g=inputx(x)
    sim=K.Sim(len(x),c.cap,seed=int(x[0]))
    sim.set_word(range(15),g)
    sim.set_word(range(15,22),q)
    sim.set_word(range(22,26),k)
    before=sim.q.copy()
    sim.run(c.ops)
    expect=~tapered(g,d,5,12,f)[0]
    got=sim.get_word(D,True)
    assert np.array_equal(got,expect),(x[got!=expect][:6],got[got!=expect][:6],expect[got!=expect][:6])
    assert not sim.q[c.free].any()
    sim.run(c.rev(c.ops))
    assert np.array_equal(before,sim.q) and not sim.sign.any() and not sim.ang.any()
def run():
    data=[]
    for f in (4,5,6):
        for cap in (35,36,37):
            if cap-f<30:continue
            c,D=make(f,cap)
            fw=c.toffolis_exp();bw=c.toffolis_exp(c.rev(c.ops))
            data.append(dict(f=f,cap=cap,forward=fw,adjoint=bw,total=fw+bw,stages=c.summary(),release=len(c.free),rows=[v[-2:] for v in c.rows],ops=len(c.ops)+len(c.rev(c.ops))))
            if cap==36:
                for a in range(1,N+1,65536):
                    x=np.arange(a,min(a+65536,N+1),dtype=np.int64)
                    simulate(c,D,f,x)
                data[-1]['random_measurement_checks']=N
            print(f,cap,fw,bw,c.summary(),flush=True)
            (ROOT/'div1.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':run()
