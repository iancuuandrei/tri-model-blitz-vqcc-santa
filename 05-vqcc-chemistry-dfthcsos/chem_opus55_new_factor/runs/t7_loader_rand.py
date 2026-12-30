import sys, time, numpy as np
sys.path.insert(0,'.')
from nf.loader import LoaderPlan, emit, batch_deltas
from nf.loader_check import check_full_xor
rng=np.random.default_rng(0)
for A,t in [(200,3),(1092,4),(1092,3),(1219,4)]:
    words=rng.integers(0,128,size=(A,75))
    d=batch_deltas(words,5)[3]
    t0=time.time(); P=LoaderPlan(d,7,t=t); 
    print('A',A,'t',t,'plan toffoli',P.toffoli(),'work',P.work_qubits(),'products',len(P.products),'highmono',len(P.needed_high_monomials()),'lowmono',len(P.needed_low_monomials()),'plan time %.1fs'%(time.time()-t0), flush=True)
    if P.work_qubits()+P.n+35<=400:
        c=emit(P)
        tof,nq=check_full_xor(c,d,7,shots=4)
        print('   emitted: toffoli',tof,'qubits',nq,'ops',len(c),'check OK', flush=True)
