# SPDX-License-Identifier: Apache-2.0
"""Unit test only. Random legal transition tables, no chemistry data."""
from proof96 import *
from hybrid96 import conditional,ptr,local_finish,ct
checkenv()
rng=np.random.default_rng(96)
q=rng.integers(0,64,(1473,75),dtype='u1')
q=q^((q&32)<<1)^planted_shift(1473)
folder=D/'smoke'
folder.mkdir(exist_ok=True)
for k,mode in [(4,20),(7,22),(10,18),(11,16),(12,'omega'),(14,'local'),(0,None),(1,None)]:
    if sys.argv[1:] and str(k) not in sys.argv[1:]: continue
    a,b=col.ends(q,k)
    if mode=='local':
        inp=np.ascontiguousarray(np.stack([a,b],1))
        h=np.ones_like(inp,'f8')
        cost=conditional(inp,h);mask=masks(80,8)
        native=ct.CDLL(str(D/'local92.dll'))
        order=np.arange(1473,dtype='i4');delta=np.zeros((1473,5),'i4')
        for s in range(5):native.optimize(1473,1,ptr(cost),ptr(order),ptr(mask),ptr(delta),s)
        b[:]=bank.physical(a^delta,b)
    elif mode:
        m=16 if mode=='omega' else mode
        L=12 if mode=='omega' else 15
        P=bank.output_basis(m,87)
        C=rng.integers(0,2,(93,1,30),dtype='u1')
        V=rng.integers(0,2,(93,L,m),dtype='u1')
        mixed=(C^(bank.features(L)@V@P)&1).reshape(-1,5,6)[:1473]
        delta=mixed@(1<<np.arange(6,dtype='u1'))
        b[:]=bank.physical(a^delta,b)
    pure(q);start=time.perf_counter()
    row=compile_batch(q,k,folder,mode,False)
    print(k,mode,row['method'],row['ccx'],row['nq'],row['checked'],time.perf_counter()-start,flush=True)

