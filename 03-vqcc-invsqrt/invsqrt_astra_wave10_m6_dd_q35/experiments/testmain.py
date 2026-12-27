# SPDX-License-Identifier: Apache-2.0
from core import *
from arithmetic import *
from bm import mainstage
def sample(m,n=20000):
    c=Tape(29+m)
    c.alloc(8)
    U=list(range(27-m));v=list(range(27-m,27))
    w,finish=mainstage(c,U,v)
    print(c.summary(),flush=True)
    s=K.Sim(n,c.cap)
    x=np.arange(s.n)+1
    x[256:]=np.random.default_rng(42).integers(1,N+1,s.n-256)
    k,d,a,p=front(x,m)
    u=2*p+pair_table(m)[0][p]-2
    y,r=main(d,m,u,9)
    s.set_word(U,u);s.set_word(v,d>>1)
    start=s.q.copy();s.run(c.ops)
    truth=((~y<<2)|(r&3))&((1<<24)-1)
    ix=np.flatnonzero(truth!=s.get_word(w))
    print('bad',len(ix),[(int(x[i]),int(d[i]),int(truth[i]),int(s.get_word(w)[i])) for i in ix[:5]],flush=True)
    inv=c.rev(c.ops);pos=len(c.ops);finish()
    for b in c.owed.values():s.bits[b]=np.zeros(s.n,bool)
    s.run(c.ops[pos:]);s.run(inv)
    print('replay',np.sum(s.q!=start),np.sum(s.sign),flush=True)
    print(top_check(d,y,m),flush=True)
if __name__=='__main__':
    sample(6)
    sample(7)
