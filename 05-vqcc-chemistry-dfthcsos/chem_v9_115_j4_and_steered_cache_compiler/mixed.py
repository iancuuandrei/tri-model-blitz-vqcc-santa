# SPDX-License-Identifier: Apache-2.0
"""Three independently steered points, coupled through the off-point cover.
All bank indices are logical indices unless explicitly marked physical.
"""
from core115 import *
from fast115 import verify
import ctypes as C
PS=(6,7,15)
L0=tuple(l for l in range(1,16) if l not in PS)
solver=C.CDLL(str(ROOT/'steer.dll')).solve_point
solver.argtypes=[C.c_int]*5+[C.c_void_p]*6+[C.c_uint64,C.c_void_p,C.c_void_p]
solver.restype=C.c_int
def pack(x):
 return np.ascontiguousarray((x.astype(np.uint32)@(np.uint32(1)<<np.arange(x.shape[-1],dtype=np.uint32))),np.uint32)
def unpack(x,r):
 return ((x[...,None]>>np.arange(r))&1).astype(np.uint8)
def p32(x):return x.ctypes.data_as(C.POINTER(C.c_uint32))
def group(M,m,seed):
 # M is the mixed residual per bank, low coordinate and independent output.
 H,L,_=M.shape
 M=M.reshape(H,L*m)
 phi=ct._gf2_nullspace(M)
 d=len(phi)
 Q=pack(phi.reshape(d,L,m))
 outs=[np.zeros(256,np.uint32) for i in range(3)]
 count=C.c_int()
 # Solve only parity-compatible target dimensions.
 plan=None
 if d and d<=128:
  for t in range(min(d,L+1)-((m*L-min(d,L+1))&1),max(0,L-5),-2):
   if ct._lib.solve_pairs_l15_group(L,m,d,t,8,p32(Q),seed+t,1,*[p32(v) for v in outs],C.byref(count)):
    plan=[tuple(int(z[i]) for z in outs) for i in range(count.value)]
    break
 if not plan:
  plan=[(1<<b,1<<l,(1<<(l+1)) if l+1<L else 0) for b in range(m) for l in range(0,L,2)]
 f=np.zeros((len(plan)*2,L*m),np.uint8)
 for i,(s,y,z) in enumerate(plan):
  for j,u in enumerate((y,z)):
   for l in ct._bits(u):
    for b in ct._bits(s):f[2*i+j,l*m+b]=1
 act=ct._gf2_solve_mat(f.T,M.T)
 assert act is not None
 return plan,act.T
def cover(D,r,seq,seed):
 h=len(D)
 M=unpack((D[:,seq]^D[:,0,None]^D[0,seq]^D[0,0]),r)
 exact=[]
 for size in ([10,10,10] if r==30 else [8,8,8] if r==24 else [10,10] if r==20 else [8]*((r+7)//8)):
  off=sum(a for a,_,_ in exact)
  size=min(size,r-off)
  if not size:break
  pl,co=group(M[:,:,off:off+size],size,seed+off)
  exact.append((size,pl,co))
 s=[];u=[];v=[];co=[];off=0
 for sz,pl,t in exact:
  for fan,y,z in pl:
   s.append(fan<<off)
   u.append(sum(1<<seq[i] for i in ct._bits(y)))
   v.append(sum(1<<seq[i] for i in ct._bits(z)))
  co.append(t)
  off+=sz
 W=np.concatenate(co,axis=1)
 return np.array(s,np.uint32),u,v,np.ascontiguousarray(W[:,::2]),np.ascontiguousarray(W[:,1::2])
def solve(D,r,cap,seed,tries=2,swaps=24,search=2):
 # One basis change per trial. Solve all points in that same basis.
 H=len(D);rng=np.random.default_rng(seed)
 best=None
 for it in range(tries):
  # Generate dense fan-outs across output groups using transvections.
  fwd=np.eye(r,dtype=np.uint8)
  for _ in range(7*r):
   a,b=rng.choice(r,2,replace=False);fwd[a]^=fwd[b]
  inv=ct._gf2_solve_mat(fwd,np.eye(r,dtype=np.uint8))
  s,u,v,F,G=cover(pack((unpack(D,r)@inv)&1),r,L0,seed+it*37)
  fan=pack((unpack(s,r)@fwd)&1)
  n=len(s);ref=np.ascontiguousarray(D[:,0])
  sol=[]
  for j,p in enumerate(PS):
   B=np.ascontiguousarray(D[:,p]);c=1+cap//3+int(j<cap%3)
   bx=None
   for trial in range(search):
    classes=np.ascontiguousarray(rng.permutation(H)%c,dtype=np.uint32)
    ans=np.zeros(swaps+c*(2*n+r),np.uint8)
    rank=C.c_int()
    t=solver(H,r,n,c,swaps,*[x.ctypes.data for x in (B,ref,classes,fan,F,G)],seed+31*it+p+trial,ans.ctypes.data,C.byref(rank))
    res=(t,classes,ans[:swaps],ans[swaps:].reshape(c,-1),rank.value)
    if bx is None or t>bx[0]:bx=res
    if search>2 and t>=min(r,(2*n*c+swaps)//(H-c)):break
   sol.append(bx)
  t=min(x[0] for x in sol)
  val=n+(3*(r-t)+1)//2+cap
  if best is None or val<best[0]:best=(val,fan,u,v,F,G,sol,t)
 return best
if __name__=='__main__':
 D=np.random.default_rng(42).integers(0,1<<24,(74,16),dtype=np.uint32)
 t=time.time();a=solve(D,24,8,115)
 print(a[0],len(a[1]),a[-1],[(x[0],sum(map(int,x[2])),x[-1]) for x in a[-2]],time.time()-t,peak())
