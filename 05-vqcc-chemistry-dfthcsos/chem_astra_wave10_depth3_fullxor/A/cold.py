# SPDX-License-Identifier: Apache-2.0
"""Cold signed continuation and radius studies at the ten-bit boundary."""
from hierarchy import *
from longfit import Long
def cleanup():
    gc.collect()
    t.cuda.empty_cache()
def entry(job):
    try:
        job()
    except t.cuda.OutOfMemoryError:
        print("CUDA allocation refused, aborting cleanly",flush=True)
        cleanup()
        raise
    finally:
        cleanup()
        print("peak allocator reserved",t.cuda.max_memory_reserved(),flush=True)
def experiment():
    M,A,G,D=setup()
    d=D/np.linalg.norm(D)
    target=M+.00232*np.outer(d,d)
    key=sys.argv[1]
    if key=='seven':
        R,B,C=7,182,68
        cuts=[(156,64,2400),(144,61,3200),(135,58,4800)]
    else:
        raise ValueError(key)
    U,W,_=initialize(M,R,B,C)
    U,W=fit(target,U,W,[
     (1600,.0013,.00028,.00009,1.e-8,.0002),
     (2400,.00048,.00004,.00002,2.e-9,3e-5),
     (3200,.00028,.000008,.000004,5.e-10,6.e-6)],key+'wide')
    for b,c,steps in cuts:
        cleanup()
        U,W=cut(target,U,W,b,c)
        cleanup()
        U,W=fit(target,U,W,[(steps,.00021,6.e-6,1.8e-6,3e-10,3e-6)],key+str(b)+'_')
        measure(U,W,M,A,G,D,key+str(b)+'c',prices=(.39,))
    cleanup()
    U,W=fit(target,U,W,[(4800,.00011,2.e-6,3.e-7,1.e-10,1.e-6),
               (4800,.00006,3.e-7,1.e-7,1.e-10,4.e-7)],key+'end',Long)
    measure(U,W,M,A,G,D,key+'-continuous')
if __name__=='__main__':entry(experiment)
