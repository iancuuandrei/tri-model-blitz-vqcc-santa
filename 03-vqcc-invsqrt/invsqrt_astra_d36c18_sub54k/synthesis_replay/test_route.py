# SPDX-License-Identifier: Apache-2.0
from core import Tape,K,np
from router import route
for drop in (1,):
 c=Tape(36)
 c.tag('END')
 word=c.alloc(7)+list(range(18))
 F=[18,19,20,21]
 c.alloc(5)
 coeff=dict(angles=[1<<(28+j) if j>=drop else 0 for j in range(33)],mask=[False]*33,add_t=False)
 route(c,F,word,coeff)
 print('route',c.toffolis_exp(),c.peak)
 n=11000
 y=np.random.default_rng(42).integers(1<<25,1<<26,n)
 k=np.arange(n)%11
 s=K.Sim(n,36)
 s.set_word(word,y)
 s.set_word(F,k)
 inp=s.q.copy()
 s.run(c.ops)
 from model import phase_word
 w=phase_word(y,k)
 w&=~((1<<drop)-1)
 diff=(s.ang+(s.sign.astype(np.uint64)<<63)-(w.astype(np.uint64)<<28)).view(np.int64)
 ix=np.flatnonzero(diff)
 print('phase mismatches',len(ix),[(int(k[i]),int(y[i]),int(diff[i]>>28)) for i in ix[:10]])
 print([(j,len(ix[k[ix]==j]),np.unique(diff[k==j]>>28)[:6]) for j in range(11)])
 assert np.array_equal(inp,s.q) and not len(ix)
