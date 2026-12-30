# SPDX-License-Identifier: Apache-2.0
"""Bounded single-threaded CPU precursor for the two cold C+4 fits.
Correlation identity avoids constructing a D x D residual in host RAM.
"""
import ctypes as ct
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(665000000),4)
import os,time,sys,json,hashlib
from pathlib import Path
assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
import numpy as np
from common import peak,sha
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(665000000),4)
Mpath=Path.cwd()/'M.npy'
assert sha(Mpath)==json.loads(Path('inputs.json').read_text())['packed_sha256']
M=np.load(Mpath,mmap_mode='r')
m2=sum(np.vdot(M[a:a+100],M[a:a+100]) for a in range(0,len(M),100))
r,b,c,n=15,95,29,76
I,J=np.tril_indices(n)
S=np.where(I==J,1.,np.sqrt(2.))
def pack(u):return u[:,I]*u[:,J]*S
def norm(u):return u/np.linalg.norm(u,axis=-1,keepdims=True)
def join(u,z):return np.r_[u.ravel(),z.ravel()]
def split(v):return v[:r*b*n].reshape(r,b,n),v[r*b*n:].reshape(r,b,c)
def retract(x):
    u,q=split(x)
    return join(norm(u),q)

