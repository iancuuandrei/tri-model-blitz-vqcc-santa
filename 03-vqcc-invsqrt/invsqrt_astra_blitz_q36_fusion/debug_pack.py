from packed import *
from affine import *
from oracle import config
from core import K
import sys
cfg=config('delta')['config']
co,h=from_config(cfg)
wts=weights(co,cfg[-1],11)
ts=np.arange(-2048,2048)
k=Tape(36);k.alloc(7)
k.tag("DEBUG")
guard,slot,r0,r1=k.alloc(4)
T=list(range(7,19))
L=[guard,slot]+list(range(7))+[r0,r1]
s=K.Sim(len(ts),36)
s.set_word(T,ts)
q=np.zeros_like(ts)
def val(m):
    if not m:return 0
    return np.bitwise_xor.reduce([ts>>i&1 if i<12 else np.ones_like(ts) for i in range(13) if m>>i&1])
for i,(w,cin) in enumerate(wts):
    start=len(k.ops)
    packed_row(k,T,L,w,cin)
    cmds=k.ops[start:]
    old=s.q.copy()
    s.run(cmds)
    lo=next(j for j,m in enumerate(w) if m)
    q=(q-(val(cin)<<lo)-sum(val(m)<<j for j,m in enumerate(w)))&2047
    a=s.get_word(L)
    bad=np.flatnonzero(q!=a)
    print(i,w,cin,k.rows[-1][-2:],len(bad),np.sum(s.q[T]!=old[T]),flush=True)
    if len(bad):
        print(list(zip(ts[bad][:8],a[bad][:8],q[bad][:8])))
        print(cmds[:34])
        break
    after=s.q.copy()
    s.run(k.rev(cmds))
    assert np.array_equal(old,s.q) and not s.sign.any(),i
    s.q=after
else:
    print('final mismatch',np.count_nonzero(((q>>1)&~1)!=(h&1022)))
