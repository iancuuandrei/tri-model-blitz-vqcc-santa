"""Integrate the two new integer divisions up to the delayed scale code."""
from divider import *
def second_stage(c,D):
    # The first sign is a real high digit already, no extra copy.
    c.tag('DIV2_LINEAR')
    src=[ONE]+list(range(15,22))+[ONE]
    u=dict(enumerate(D))
    for i in range(8,-3,-1):
        lo=max(0,i)
        s=u[i+10]
        win=[u[j] for j in range(lo,i+10)]
        cin=None if i>=0 else s if i==-1 else src[1]
        row(c,s,src[lo-i:],win,cin)
    u[-1]=c.alloc()[0];c.xor(u[-1],u[8],src[1])
    for i in range(-3,-10,-1):
        s=u[i+10];win=[u[j] for j in range(-1,i+10)]
        j=-1-i;a,b=src[j-2],src[j-1]
        for w in win:c.xor(w,ONE,s)
        if a==ONE:
            # MAJ(1,b,~s) yields b when s else 1. Its sum is b xor s.
            c.x(s)
        else:c.cx(a,s)
        core.plus(c,[a]+src[j:],[b]+win,s)
        if a==ONE:c.x(s)
        else:c.cx(a,s)
        c.cx(s,b)
        for w in win:c.xor(w,ONE,s)
    c.tag('DIV2_RESIDUAL')
    at=len(c.ops);debt=c.hmr(u[-1])
    def restore():
        c.xor(u[-1],u[8],src[1])
        for i in range(-3,-10,-1):
            s=u[i+10];j=-1-i;a,b=src[j-2],src[j-1]
            c.xor(u[-1],a,src[j]);c.xor(b,a)
            c.ccx(s,b,u[-1]);c.xor(b,a)
        c.z(u[-1],debt)
    c.install(at,restore);c.free_([u[-1]])
    c.flip(D[:-1])
    return D
def build(f=5,cap=36):
    c,D=make(f,cap)
    # P9 is the AND of the high and low k digits, which are still present.
    # HMR+CZ discards it free. It is not required by the NORM adjoint.
    c.tag('RELEASE')
    at=len(c.ops);c.and_erase(22,25,c.rare)
    c.install(at,lambda:None)
    P=second_stage(c,D)
    return c,P
def verify(f,cap,n):
    c,P=build(f,cap)
    st=c.summary()
    print(f,cap,c.toffolis_exp(),c.toffolis_exp(c.rev(c.ops)),st,flush=True)
    for i in range(0,n,65536):
        x=np.arange(i+1,min(n,i+65536)+1,dtype=np.int64)
        k,norm,q,d,g=inputx(x)
        sim=K.Sim(len(x),c.cap,seed=i+1)
        sim.set_word(range(15),g)
        sim.set_word(range(15,22),q)
        sim.set_word(range(22,26),k)
        before=sim.q.copy()
        sim.set_word([c.rare],k==9)
        sim.run(c.ops)
        expect=second(~tapered(g,d,5,12,f)[0],d)
        got=sim.get_word(P,True)
        assert np.array_equal(got,expect),(x[got!=expect][:6],got[got!=expect][:6],expect[got!=expect][:6])
        assert not sim.q[c.free].any()
        sim.run(c.rev(c.ops))
        assert np.array_equal(before,sim.q) and not sim.sign.any() and not sim.ang.any()
    return dict(f=f,cap=cap,stages=st,forward=c.toffolis_exp(),adjoint=c.toffolis_exp(c.rev(c.ops)),free=len(c.free),tested=n,op_count=len(c.ops)+len(c.rev(c.ops)),sign_failures=0,arithmetic_failures=0)
if __name__=='__main__':
    data=[]
    for f,cap,n in [(5,36,N),(6,36,65536),(4,36,65536),(5,35,65536)]:
        data.append(verify(f,cap,n))
        (ROOT/'pair.json').write_text(json.dumps(data,indent=2)+'\n')
