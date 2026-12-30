"""Close the nonlinear-residual prototype with U0 as the scale flag."""
from recurrence import *
import support as W
from class_opt import one_product
from logic import factors,plain
import pairroute
from endpoint import recode
from functools import lru_cache

def numeric(x):
    k,q,D,p,U,y,r,_=run_point(x,KW,parity=2,code=(0,1,3))
    return k,q,p,U,y,r
coeff=dict(mask=[False]*33,angles=[(1<<(28+i))+a for i,a in enumerate(chosen['sol']['delta'])],add_t=False,one_direct_t=True,mode=4)
@lru_cache(None)
def classes():
    x=np.arange(1,256,dtype=np.int64)
    k,q,_,u,y,r=numeric(x)
    pre=((u>>1)&524287)+((q&127)<<19)
    post=(y&33554431)+((q&7)<<25)+((r&3)<<28)
    out=[]
    for v,n in [(pre,26),(post,30)]:
        pol=one_product([((v>>j)&1)[:63]for j in range(n)],(k[:63]==8).astype(int))[1]
        assert len(factors(pol)[1])==1
        out.append(pol)
    return out

def seed(c,P):
    # g now serves as U[0] throughout the divisor. k=8 and k=9 have
    # zero in U[0]. k=9 also toggles a single digit of P.
    a,b,d,g=F
    c.tag('FOLD_K');at=len(c.ops)
    t=c.and_compute(a,g)
    c.cx(t,P[0]);c.xor(a,g,t);c.cx(g,b);c.cx(g,d)
    mt=c.hmr(t);c.free_([t]);c.x(g)
    def undo():
        c.x(g)
        W.ctrl_poly(c,P+V,classes()[0],g,a)
        c.cx(g,b);c.cx(g,d)
        c.cz(g,a,mt);c.ccx(g,a,P[0])
    c.install(at,undo)
    return [g]+P

def end(c,reg):
    c.tag('END')
    parts={}
    i=len(c.ops)
    def mark(name):
        nonlocal i
        parts[name]=c.toffolis_exp(c.ops[i:]);i=len(c.ops)
    word,restore=recode(c,V,reg)
    # Save the last q bit until the scale flag has been decoded. Reuse this
    # very line. Reinsert its original measurement before digit restoration.
    g=V[5];last=c.ops.pop()
    assert last[:2]==('HMR',g);c.reclaim([g])
    mark('recode')
    sig=word+V[:3]+reg[:2]
    def flag():
        c.xor(g,ONE,reg[0],word[7],word[6],V[1])
        c.cx(word[6],word[5]);c.cx(V[1],V[0])
        c.ccx(word[5],V[0],g)
        c.cx(V[1],V[0]);c.cx(word[6],word[5])
    def other():
        W.ctrl_poly(c,sig,classes()[1],g,F[0])
        c.cx(g,F[1]);c.cx(g,F[2])
    flag();other()
    mark('decode')
    k9=pairroute.route(c,F[:3]+[g],word,coeff)
    c.zp(k9,1<<62)
    c.and_erase(g,F[0],k9)
    mark('route')
    other();flag()
    c.ops.append(last);c.free_([g])
    mark('restore_scale')
    restore();mark('restore_digits')
    return parts

def create(first=build_first):
    c,D=first()
    firstcost=c.toffolis_exp()+c.toffolis_exp(c.rev(c.ops))
    cap=c.cap
    if cap>36:
        # Move retained low digits out of the 36-wire bank. DIV2 and MAIN
        # retain their original placements and cannot borrow any of them.
        for w in list(c.retained):
            if w>=36:continue
            q=next(t for t in range(36,cap) if t not in c.retained)
            c.swap(w,q)
            if q in D:D[D.index(q)]=w
            else:c.reclaim([q]);c.free_([w])
            c.retained[c.retained.index(w)]=q
        for w in list(D):
            if w<36:continue
            q=next(t for t in c.free if t<36)
            c.reclaim([q]);c.swap(w,q);c.free_([w]);D[D.index(w)]=q
        c.free=[t for t in c.free if t<36]
        assert len(c.free)==6
        c.cap=36;c.live=30
    P=second_stage(c,D)
    U=seed(c,P)
    assert len(c.free)==6
    reg,finish=W.top(c,U,V,F[:3],coeff)
    undo=c.rev(c.ops)
    ep=end(c,reg)
    finish()
    st=c.summary()
    fw,rev=W.front(c)
    ledger=[('NORM_ROOT_CENTRE',22,36,c.toffolis_exp(fw),c.toffolis_exp(rev))]+[(key,n+3,p+3,x,y) if cap>36 and key in ('DIV2_LINEAR','DIV2_RESIDUAL','FOLD_K','BM_HEAD','BM','BM_TAIL','END') else (key,n,p,x,y) for key,n,p,x,y in st]
    c.ops=fw+c.ops+undo+rev
    assert sum(s[3]+s[4] for s in ledger)==c.toffolis_exp()
    c.cap=cap;c.next=cap
    other=c.toffolis_exp()-firstcost
    return c,dict(stages=ledger,endpoint=ep,peak=c.peak,nonlinear_division=firstcost,outside=other,
                  strict_budget=58000/cap-other-chosen['sol']['charge'])

def run(name='first',first=build_first):
    c,data=create(first)
    print(data,flush=True)
    W.verify(c,chosen['sol'],numeric,8192)
    W.emit(c,data,HERE/name,chosen['sol'])

if __name__=='__main__':run()

