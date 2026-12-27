# SPDX-License-Identifier: Apache-2.0
"""Coordinate fitting for the verifier's assigned-eigenvalue reconstruction."""
import ctypes
from evaluate import *
def polish(h,ow,b,steps=32,seed=192,stride=None,slots=0):
    lib=ctypes.CDLL(str(Path("one.dll" if os.name=='nt' else "one.so").resolve()))
    sweep=lib.sweep
    sweep.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*2+[ctypes.c_void_p,ctypes.c_int]
    stride=np.ascontiguousarray(np.ones(n-1) if stride is None else stride,dtype=np.int64)
    h=np.ascontiguousarray(h,dtype=float)
    word=np.ascontiguousarray(ow,dtype=np.int64).copy()
    ee=np.ascontiguousarray(edges,dtype=np.int64)
    rng=np.random.default_rng(seed)
    ev,vec=np.linalg.eigh(h)
    best=assignment(h,from_words(word,b))
    bw=word.copy()
    for k in range(steps):
        rows=from_words(word,b)
        ri,ci=linear_sum_assignment(-np.abs(rows@vec))
        vals=np.empty_like(ev)
        vals[ri]=ev[ci]
        order=np.asarray(np.argsort(-abs(vals)) if k==0 else rng.permutation(n),dtype=np.int64)
        edits=sweep(*(z.ctypes.data for z in [word,ee,vals,h,order]),b,min(16,2**(b-1)),stride.ctypes.data,slots)
        err=assignment(h,from_words(word,b))
        if err<best:
            best=err
            bw=word.copy()
        if edits==0:break
    return bw,best
if __name__=="__main__":
    ev=Evaluator()
    for name in sys.argv[1:]:
        f=np.load(name+'.npz')
        b=int(f['bits'])
        assert float(f['progress'])==1.
        u=from_words(f['angle_words'],b)
        row,w,off,h,ow=ev.eval(u,f['w'],b,target=3.9151)
        print(name,row,flush=True)
        ow,err=polish(h,ow,b)
        print(name,'e1 polished',err,flush=True)

