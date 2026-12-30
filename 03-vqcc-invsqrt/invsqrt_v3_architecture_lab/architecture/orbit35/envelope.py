# SPDX-License-Identifier: Apache-2.0
from env35 import *
import ctypes as ct
from round_search import cache
def measure(rad=4,freeze=255):
    dll=ct.CDLL(str(ROOT/'evaluate.dll'));void=ct.c_void_p
    dll.envelope.argtypes=[void,ct.c_int,void,void,void,void,ct.c_int,ct.c_int]
    dll.envelope.restype=None
    db=front(0);ref=cache();cfg=read(W/'body_select0.json')
    taps=np.zeros(16,np.uint32)
    for k,j in cfg['cnot']:
        i=0 if k=='input' else 15 if k=='v' else int(k[4:])
        taps[i]^=1<<j
    coef=np.array(cfg['phase_fit']['delta'],np.int64)
    g=delta(specs()[0]).astype(np.int32)
    data=np.zeros(N,dtype=[('ref','u8'),('tol','i8'),('p','i4'),('q','u1'),('k','u1'),('pad','u2')])
    for key in ('ref','tol'):data[key]=ref[key]
    for key in ('p','q','k'):data[key]=db[key]
    arr=np.full((len(g),rad*2+1),1<<60,np.int64)
    dll.envelope(data.ctypes.data,N,g.ctypes.data,taps.ctypes.data,coef.ctypes.data,arr.ctypes.data,rad,freeze)
    print('baseline',arr[:,rad].min(),flush=True)
    assert arr[:,rad].min()==28958391
    print('allowed',np.sum(arr>0,axis=0),flush=True)
    return arr
if __name__=='__main__':
    data=measure()
    np.save(ROOT/'allowed.npy',data)
    np.save(ROOT/'unfrozen.npy',measure(freeze=0))
