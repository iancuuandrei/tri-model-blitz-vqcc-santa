# SPDX-License-Identifier: Apache-2.0
from core import *
from polynomial_dd import *
from lift import *
import traceback
def probe(m,L,g,off,mid,extra=0):
    cfg=derive(m,L,g);cfg['bias']+=off
    print(m,L,g,off,mid,flush=True)
    spec=plan(cfg,mid)
    if not spec:return print('NO PLAN')
    for pair in cfg['pred']:print([(r['A'],r['B'],r['s'],len(r['terms'])) for r in pair])
    c=Tape(29+m);P=list(range(26-m));c.alloc(7+extra)
    try:U=emit(c,P,spec)
    except Exception:print(c.summary());traceback.print_exc();return
    print(c.summary(),flush=True)
    print(sum(a+b for *_,a,b in c.summary()))
    s=K.Sim(3000,c.cap)
    p=np.random.default_rng(42).integers(-(1<<(25-m))+5000,(1<<(25-m))-9000,s.n)
    u=evaluate(p,spec)
    s.set_word(P,p)
    prior=s.q.copy();s.run(c.ops)
    print('out',np.sum(s.get_word(U,True)!=u),'free',np.sum(s.q[c.free]),flush=True)
    assert np.array_equal(s.get_word(U,True),u)
    s.run(c.rev(c.ops))
    print('returned',np.sum(s.q!=prior),np.sum(s.sign),flush=True)
    assert not np.any(s.q!=prior) and not s.sign.any()
if __name__=='__main__':
    for job in [(6,7,1,2,10),(7,8,1,-3,10),(6,6,1,1,10),(7,7,1,1,10)]:
        try:probe(*job)
        except Exception:traceback.print_exc()
