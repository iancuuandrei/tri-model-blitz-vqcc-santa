"""F4 with exact virtual parity. Emit both directions and test sign handling."""
from rounding import *
from pair import Tape, ONE, core, row, K, second_stage
def build(cap):
    c=Tape(cap)
    c.tag('DIV1')
    c.alloc(4)
    c.rare=c.alloc()[0]
    top=c.alloc()[0];c.cx(14,top)
    r=dict(enumerate(range(15)));r[15]=top
    div=[ONE]+list(range(15,22))+[ONE]
    for i in range(5,-13,-1):
        if -4<=i<0:r[i]=c.alloc()[0]
        lo=max(i,-4); j=lo-i
        win=[r[t] for t in range(lo,i+10)];s=r[i+10]
        if not j:
            row(c,s,div,win)
            continue
        for w in win:c.xor(w,ONE,s)
        if j==1:
            c.x(s); core.plus(c,div[j:],win,s); c.x(s)
        elif j==2:
            a=div[j-1]
            core.plus(c,[ONE]+div[j:],[a]+win,s)
            c.xor(a,ONE,s)
        else:
            a,b=div[j-1],div[j-2]
            c.cx(a,s)
            core.plus(c,[a]+div[j:],[b]+win,s)
            c.cx(a,s);c.cx(s,b)
        for w in win:c.xor(w,ONE,s)
    c.tag('DIV1_RESIDUAL')
    at=len(c.ops);e=r[-4];debt=c.hmr(e)
    def restore():
        c.x(e)  # row i=-4, odd d
        for j in range(1,9):
            s=r[6-j]
            c.xor(e,div[j],div[j-1])
            if j==1: c.cx(s,e)
            else:
                a,b=div[j-1],div[j-2]
                c.xor(a,b);c.ccx(s,a,e);c.xor(a,b)
        c.z(e,debt)
    c.install(at,restore);c.free_([e])
    c.x(top)
    D=[r[t] for t in range(-3,16)]
    c.tag('RELEASE')
    at=len(c.ops);c.and_erase(22,25,c.rare)
    c.install(at,lambda:None)
    return c,second_stage(c,D)
def test(cap,amount):
    c,P=build(cap);rev=c.rev(c.ops)
    v=dict(cap=cap,forward=c.toffolis_exp(),adjoint=c.toffolis_exp(rev),total=c.toffolis_exp()+c.toffolis_exp(rev),stages=c.summary(),samples=amount)
    print(v,flush=True)
    for i in range(0,amount,65536):
        x=np.arange(i+1,min(i+65536,amount)+1,dtype=np.int64)
        k,n,q,d,g=inputx(x)
        sim=K.Sim(len(x),c.cap,seed=i+1)
        sim.set_word(range(15),g)
        sim.set_word(range(15,22),q)
        sim.set_word(range(22,26),k)
        before=sim.q.copy()
        sim.set_word([c.rare],k==9)
        sim.run(c.ops)
        pred=second(~tapered(g,d,5,12,5)[0],d)
        got=sim.get_word(P,True)
        assert np.array_equal(got,pred),(x[got!=pred][:4],got[got!=pred][:4],pred[got!=pred][:4])
        assert not sim.q[c.free].any()
        sim.run(rev)
        assert np.array_equal(sim.q,before) and not sim.sign.any() and not sim.ang.any(),(np.where((sim.q!=before).any(axis=1)),int(sim.sign.sum()))
    v.update(arithmetic_failures=0,sign_failures=0)
    return v
if __name__=='__main__':
    out=[]
    for cap in [36,35]:
        out.append(test(cap,65536))
        (HERE/'virtual.json').write_text(json.dumps(out,indent=2)+'\n')
    if '--full' in sys.argv:
        (HERE/'virtual_full.json').write_text(json.dumps(test(36,N),indent=2)+'\n')
