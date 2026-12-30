"""Second division in the reciprocal-coordinate design, actual 35-line circuit.
Adapted from the measured 7-bit proof in ../new_linear/pair.py.
"""
from pathlib import Path
import numpy as np
import sys,json,hashlib,os
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parent/'chair/fusion36'))
import core
from core import row,ONE,K
V=list(range(21,26))
D=list(range(21))
F=[26,27,28]
def emit(cap=35):
    c=core.Tape(cap)
    c.free=[i for i in reversed(range(29,cap))];c.live=29
    c.tag('DIV2_RECIP')
    src=[ONE]+V+[ONE]
    u=dict(enumerate(D))
    for i in range(12,-3,-1):
        lo=max(0,i)
        s=u[i+8]
        win=[u[j] for j in range(lo,i+8)]
        cin=None if i>=0 else s if i==-1 else src[1]
        row(c,s,src[lo-i:],win,cin)
    u[-1]=c.alloc()[0];c.xor(u[-1],u[6],src[1])
    for i in range(-3,-8,-1):
        s=u[i+8];win=[u[j] for j in range(-1,i+8)]
        j=-1-i;a,b=src[j-2],src[j-1]
        for w in win:c.xor(w,ONE,s)
        if a==ONE:c.x(s)
        else:c.cx(a,s)
        core.plus(c,[a]+src[j:],[b]+win,s)
        if a==ONE:c.x(s)
        else:c.cx(a,s)
        c.cx(s,b)
        for w in win:c.xor(w,ONE,s)
    c.tag('DISCARD')
    at=len(c.ops);debt=c.hmr(u[-1])
    def restore():
        c.xor(u[-1],u[6],src[1])
        for i in range(-3,-8,-1):
            s=u[i+8];j=-1-i;a,b=src[j-2],src[j-1]
            c.xor(u[-1],a,src[j]);c.xor(b,a)
            c.ccx(s,b,u[-1]);c.xor(b,a)
        c.z(u[-1],debt)
    c.install(at,restore);c.free_([u[-1]])
    c.flip(D[:-1])
    return c
def check(cap=35,limit=3133452):
    a=np.load(d/'state5.npy',mmap_mode='r')
    assert hashlib.sha256(a).hexdigest()==json.loads((d/'check5.json').read_bytes())['data_sha256']
    c=emit(cap)
    undo=c.rev(c.ops)
    out=dict(peak=max(c.stage_peaks.values()),cap=cap,forward=c.toffolis_exp(),reverse=c.toffolis_exp(undo),stages=c.summary(),ops=len(c.ops)+len(undo))
    print(out,flush=True)
    for i in range(0,limit,65536):
        code,p,q,k,y,r=a[i:min(limit,i+65536)].T
        sim=K.Sim(len(code),cap,seed=4411+i)
        sim.set_word(D,code)
        sim.set_word(F,np.minimum(k,7))
        sim.set_word(V,q&31)
        before=sim.q.copy()
        sim.run(c.ops)
        got=sim.get_word(D,True)
        assert np.array_equal(got,p),(i,np.sum(got!=p),got[:8],p[:8])
        assert not sim.q[c.free].any() and np.array_equal(sim.q[V+F],before[V+F])
        sim.run(undo)
        assert np.array_equal(before,sim.q) and not sim.sign.any() and not sim.ang.any()
    out.update(rows=limit,data_mismatches=0,sign_failures=0,dirty=0,outcomes='one sampled transcript for each x')
    print('pass',limit,flush=True)
    (d/f'divider5_q{cap}_{limit}.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':check(*map(int,sys.argv[1:]))

