"""Bench the fused square and Taylor tail, without any segmented tail tables."""
from r3_numeric import *
from core import Tape
from guard import accumulate
from logic import plain
from predict import wave
from r2_verify import Sim
import random
from itertools import combinations
def spec(g,L=2,deg=6):
    n=22-L
    # T is *signed*. Center the missing bits at 2^(L-1).
    t=np.arange(1<<n,dtype=np.int64)
    ph=(sg(t,n)<<L)+(1<<(L-1))
    # F = P + round(Pmid/8 + 9*C/16 - passenger/4).
    y=(ph/8+9*poly(ph,deg)/16384)*(1<<g)
    wt=np.rint(-2*wave(y)).astype(np.int64)
    wt[0]=0
    terms={int(i):int(wt[i]) for i in np.flatnonzero(wt)}
    # Transform the rounded Walsh spectrum back, avoiding a dense design matrix.
    # sum a_i parity_i = (sum a_i - sum a_i (-1)^i)/2.
    approx=(wt.sum()-np.rint(wave(wt)*len(wt)).astype(np.int64))//2
    bias=int(np.rint(np.mean(y-approx)))+(1<<(g-1))
    if g>=2:terms[1<<n]=-(1<<(g-2))
    terms[2<<n]=-(1<<(g-1))
    return terms,bias,approx+bias
def issue(g,L=2,carry=True,deg=6,check=True):
    terms,bias,TAB=spec(g,L,deg)
    data=load('d4')
    stat=dict(g=g,L=L,carry=carry,deg=deg,ncoef=len(terms))
    c=Tape(34);c.alloc(8);c.tag('HO_low')
    P=list(range(22));T=P[L:]+[22,23]
    lo=c.alloc(g-1);W=lo+P[:L]+c.alloc(int(carry))
    if len(c.free)<2:return dict(stat,short=2-len(c.free))
    accumulate(c,T,W,terms,bias)
    if g==2:
        # Bit 1 is quadratic, and can be recomputed from the retained inputs.
        def val(x):
            return ((bias+sum(a*((x&i).bit_count()&1) for i,a in terms.items()))>>1)&1
        e=val(0);ln=[val(1<<j)^e for j in range(len(T))]
        anf=[()] if e else []
        anf.extend((j,) for j,t in enumerate(ln) if t)
        anf.extend((j,i) for i,j in combinations(range(len(T)),2) if val((1<<j)|(1<<i))^e^ln[i]^ln[j])
        c.erase_later(lo[0],lambda:plain(c,lo[0],T,anf))
    if g==3:
        # Replay into both prior guard lines at the start of the inverse.
        pos=len(c.ops);marks=[c.hmr(w) for w in lo]
        def rebuild():
            accumulate(c,T,lo,terms,bias,replay=True)
            for w,b in zip(lo,marks):c.z(w,b)
        c.install(pos,rebuild);c.free_(lo)
    inv=c.rev(c.ops)
    stat.update(rows=len(c.rows),stages=c.summary(),products=c.toffolis_exp()+c.toffolis_exp(inv))
    if not check:return stat
    rng=random.Random(995)
    low=W[g-1:]
    for x in chunks():
        I=idx(x);z=data[I];p=z['p'].astype(np.int64);k=main_k(x,'d4');r=(k>>1)&3
        sim=Sim(len(x),34,rng)
        sim.load(P,p);sim.load([22,23],r);sim.load([24,25],(k&1)|((k>>2)&2));sim.load(range(26,30),z['d']>>1)
        orig=sim.q.copy();sim.run(c.ops)
        y=((p&((1<<L)-1))+((TAB[(p>>L)&(len(TAB)-1)]-((r<<(g-1))>>1))>>g))
        sim.test(low,y)
        assert not any(sim.q[u] for u in c.free)
        sim.run(inv);assert not sim.sign and sim.q==orig
    stat.update(n=N,peak=peak())
    return stat
if __name__=='__main__':
    out={}
    for g,carry in [(2,True),(3,False)]:
        for deg in (2,6):
            key=str((g,carry,deg))
            try:out[key]=issue(g,2,carry,deg)
            except Exception as e:
                import traceback;traceback.print_exc();out[key]=dict(error=repr(e)[:160])
            print(key,out[key],flush=True)
            Path('r3_square.json').write_text(json.dumps(out,indent=2)+'\n')
