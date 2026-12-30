# SPDX-License-Identifier: Apache-2.0
"""Single-thread driver. Keep the upstream compiler files untouched."""
import core115 as c
from fast115 import verify
c.check=verify
cut=c.ct._steer_cut_call
pairs=c.ct._lib.solve_pairs_l7_fwht
def bounded(H,L,G,r,budget,*args):
 return cut(H,L,G,r,min(1536 if H<=200 else 768,budget),*args)
def shortbeam(m,d,dt,bw,phi,seed,restarts,threads,*rest):
 if dt>min(20,(m+8)//2) or 2*dt<m-4 or m>=25:return 0
 return pairs(m,d,dt,10,phi,seed,1,1,*rest)
import ctypes
lib=ctypes.CDLL(str(c.ROOT/'cover.dll'))
lib.plane.argtypes=pairs.argtypes
lib.plane.restype=pairs.restype
c.ct._lib.solve_pairs_l7_fwht=lib.plane
c.ct._steer_cut_call=bounded
if __name__=='__main__':
 for s in c.sys.argv[1:]:
  a,j,*idx=map(int,s.split(','))
  c.chain(a,j,*idx)



