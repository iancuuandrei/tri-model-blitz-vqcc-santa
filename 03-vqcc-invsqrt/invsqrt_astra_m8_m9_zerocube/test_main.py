# SPDX-License-Identifier: Apache-2.0
from mainstage import mainstage
from core import *
from model import norm,main
from endpoint import recode
def check(m,md):
    c=Tape(29+m)
    c.alloc(8)
    U=list(range(27-m));v=list(range(27-m,27))
    w,finish=mainstage(c,U,v,{'mode':md})
    print(m,c.summary(),flush=True)
    s=K.Sim(30000,c.cap)
    x=np.arange(s.n)+1
    x[256:]=np.random.default_rng(42).integers(1,3133453,s.n-256)
    k,n,d,r=norm(x,m)
    u=np.rint((2.**(9-m)*d/np.sqrt(n)-1)*(1<<27)).astype(np.int64)-3
    y,r=main(d,m,u,mode=md)
    s.set_word(U,u);s.set_word(v,d//2)
    start=s.q.copy();s.run(c.ops)
    truth=((~y<<2)|(r&3))&((1<<24)-1)
    ix=np.flatnonzero(truth!=s.get_word(w))
    print('bad',len(ix),[(int(x[i]),int(d[i]),int(truth[i]),int(s.get_word(w)[i])) for i in ix[:3]],flush=True)
    inv=c.rev(c.ops);pos=len(c.ops)
    c.tag('END')
    got,restore=recode(c,v,w)
    s.run(c.ops[pos:]);pos=len(c.ops)
    print('bad high',np.sum(s.get_word(got)!=(y&((1<<25)-1))),flush=True)
    restore();finish();s.run(c.ops[pos:]);s.run(inv)
    print('replay',np.sum(s.q!=start),np.sum(s.sign),flush=True)
    assert not len(ix) and np.array_equal(s.q,start) and not np.any(s.sign)
if __name__=='__main__':
    for m in [8,9,10]:
        try:check(m,4)
        except Exception:
            import traceback;traceback.print_exc()
