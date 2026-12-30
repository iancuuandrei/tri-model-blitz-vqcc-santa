# SPDX-License-Identifier: Apache-2.0
"""A real 23-bit forward AND reverse head at Q35. Reuse the adjoint
orientation programs from chair/fusion36/reduced.py in both directions.
No separate six-bit Q0 or p(v)*d in this implementation.
"""
from center import *
from head import init
from reduced import SPEC
from program import via,program

def specprog(t):
    _,n,*z=SPEC[t]
    def bits(a):return [i for i in range(n+3) if a>>i&1]
    gates=[dict(left=bits(z[2*i]),right=bits(z[2*i+1])) for i in range(3)]
    gates.extend(dict(left=bits(z[7+2*i]),right=bits(z[8+2*i])) for i in range(z[6]))
    out=bits(z[-1])+list(range(n+3,n+len(gates)))
    if z[-1]>>(n+3):out.append(-1)
    return dict(inputs=['a'+str(i) for i in range(n)],gates=gates,outputs=[out])

def head(cap=35):
    c=Tape(cap);c.reclaim(range(22,30))
    q=list(range(20,27));r=list(range(20))+c.alloc(3)
    src=[ONE]+q+[ONE]
    c.tag('INIT')
    init(c,q,r)
    def frame(inputs,prog,flip=False):
        for a in r[14:22]:c.cx(r[13],a)
        if flip:c.x(r[13])
        via(c,inputs,r[13],prog,r[:3],initial_zero=False)
        for a in r[14:22]:c.cx(r[13],a)
    for t in (16,15,14,13):
        c.tag('ORIENT'+str(t))
        pr=specprog(t)
        frame(q[8-len(pr['inputs']):]+[r[22]],pr,t==16)
        c.tag('ADD'+str(t))
        plus(c,src,r[t:23])
    c.tag('HIGH')
    c.x(r[22]);frame(q[::-1][:6]+[r[22]],program('w22'));c.x(r[22])
    c.tag('ROW12')
    core.row(c,r[22],src,r[12:22])
    return c,r,q

def check(cap=35,last=N):
    c,r,v=head(cap);rev=c.rev(c.ops)
    print(c.summary(),flush=True)
    stats=dict(cap=cap,peak=c.peak,forward=c.toffolis_exp(),reverse=c.toffolis_exp(rev),
               total=c.toffolis_exp()+c.toffolis_exp(rev),stages=c.summary(),samples=last)
    db=cache()
    bad=0;bad_sign=0;worst=0;seen={}
    for x in batches(last):
        a=db[x[0]-1:x[-1]]
        k=a['k'].astype(np.int64);q=a['q'].astype(np.int64)
        p=a['p'].astype(np.int64)^np.maximum(0,k-7)
        d=2*q+1;u=corr(p);y,rem=main(q,u)
        sim=K.Sim(len(x),cap,seed=127+int(x[0]))
        sim.set_word(r[:20],u);sim.set_word(v,q-128);sim.set_word([27,28,29],np.minimum(k,7))
        start=sim.q.copy()
        sim.run(c.ops)
        got=sim.get_word(r[:22],True);lost=sim.get_word([r[22]])
        want=(1<<27)+u-((((1<<27)+u)//(d<<13)*2+1)*d<<12)
        diff=(got!=want)
        bad+=int(np.sum(diff));bad_sign+=int(np.sum(lost!=((~y>>20)&1)))
        if diff.any() and not worst:
            first=int(diff.argmax());worst=int(x[first])
            print('first head failure',worst,got[first],want[first],flush=True)
        assert not sim.q[c.free].any()
        for pair in np.unique(((q-128)<<2)|((got<0).astype(np.int64)<<1)|lost):
            seen.setdefault(int(pair)>>1,set()).add(int(pair)&1)
        sim.run(rev)
        assert np.array_equal(sim.q,start) and not sim.sign.any() and not sim.ang.any()
    stats.update(wrong_residue=bad,wrong_sign=bad_sign,first_failure=worst,
                 classifier_cells=len(seen),ambiguous=sum(len(s)>1 for s in seen.values()))
    print({k:v for k,v in stats.items() if k!='stages'},flush=True)
    if last==N:save(f'head{cap}.json',stats)
if __name__=='__main__':check(35,8192 if '--quick' in sys.argv else N)
