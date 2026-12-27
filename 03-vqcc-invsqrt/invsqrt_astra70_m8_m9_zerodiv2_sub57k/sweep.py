# SPDX-License-Identifier: Apache-2.0
"""Astra 70. One Windows worker. Numeric separation in integer ticks, full x or streaming."""
import os,sys,ctypes as ct,math,json,time,warnings,gc
from pathlib import Path
from dataclasses import dataclass,asdict,replace
import numpy as np

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'kit'))
from numeric import reference
N=3133452
lib=ct.CDLL(str(BASE/('sweep.dll' if os.name=='nt' else 'libsweep70.so')))
V=ct.c_void_p
lib.words.argtypes=[V,ct.c_int]+[V]*6
lib.words.restype=None
lib.sep.argtypes=[ct.c_int]+[V]*4+[ct.c_int64]*2+[V]*3
def arr(*args):
 for x in args:
  if x is None:yield None;continue
  assert x.flags.c_contiguous
  yield x.ctypes.data
def rss():
 if os.name=='nt':
  h=ct.c_void_p(-1)
  buf=(ct.c_ulonglong*10)()
  assert ct.windll.psapi.GetProcessMemoryInfo(h,ct.byref(buf),ct.sizeof(buf))
  return int(buf[1])
 import resource
 return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
def check():
 b=rss()
 assert b<500_000_000,b
 return b
@dataclass(frozen=True)
class Spec:
 m:int=9;dd:int=0;mode:int=0;bins:int=0;depth:int=0
 f:int=16;g1:int=6;g2:int=1;r1:int=3;r2:int=6
 ho:int=1;B:int=6;bias:int=0;tail:int=0;route:int=0;sat:int=0
 def cfg(self):return np.array(list(asdict(self).values()),np.int32)
def trace(c,x):
 x=np.ascontiguousarray(x,dtype=np.int32)
 w=np.empty(len(x),np.int64);t=np.empty((len(x),8),np.int32);s=np.empty(7,np.int64);v=c.cfg()
 lib.words(v.ctypes.data,len(x),*arr(x,w,None,None,t,s))
 return t.astype(np.int64),w
def setup():
 ref=BASE/'reference.bin'
 if not ref.is_file():
  temp=BASE/'reference.partial'
  with temp.open('wb') as file:
   for i in range(0,N,65536):
    x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
    t,y=reference(x)
    np.stack([t,y.view(np.uint64)],axis=1).tofile(file)
  temp.replace(ref)
 assert ref.stat().st_size==16*N
 a=np.fromfile(ref,np.uint64).reshape(-1,2)
 return a[:,0].copy(),a[:,1].view(np.int64).copy()
class Test:
 def __init__(self):
  self.tar,self.tol=setup()
  self.w=np.empty(N,np.int64);self.err=np.empty(N,np.int64)
  self.ids=np.empty(N,np.int32);self.gaps=np.empty(N,np.int64)
  self.s=np.empty(7,np.int64)
 def run(self,c):
  a=c.cfg()
  lib.words(a.ctypes.data,N,*arr(None,self.w,self.err,self.tar,None,self.s))
  self.c=c
  return dict(spec=asdict(c),domain=N,Qs=[c.m+28,c.m+29],stats=dict(zip('y_range_errors umin umax pmin pmax sign_flips u_wrap'.split(),map(int,self.s))))
 def lp(self,r=33,early=True,verify=True):
  from scipy.optimize import linprog,OptimizeWarning
  drop=33-r;w=self.w>>1 if drop else self.w
  e=self.err-((self.w&1)<<28) if drop else self.err
  cuts=set(range(65))|set(np.linspace(0,N-1,200,dtype=int).tolist())
  low=np.zeros(2,np.int64);table=np.zeros((3,2048),np.int64)
  def sep(d,bound):
   dd=np.zeros(33,np.int64);dd[:r]=d
   for i in range(11):table[:,1<<i:2<<i]=table[:,:1<<i]+dd[i::11,None]
   return lib.sep(N,*arr(w,e,self.tol,table),0,int(bound),*arr(low,self.ids,self.gaps))
  def add(n,k):
   ids=self.ids[:n]
   if n>k:ids=ids[np.argpartition(self.gaps[:n],k-1)[:k]]
   cuts.update(ids.tolist())
  n=sep(np.zeros(r,np.int64),0)
  meta=dict(rotations=r,unfitted_bad=n,unfitted_margin=int(low[0]),unfitted_worst=int(low[1]+1))
  add(n,140)
  for step in range(80):
   ix=np.array(sorted(cuts));a=(w[ix,None]>>np.arange(r))&1
   b=np.r_[self.tol[ix]-e[ix],self.tol[ix]+e[ix]]
   A=np.column_stack([np.vstack([a,-a]),np.ones(2*len(ix),np.int64)])
   with warnings.catch_warnings():
    warnings.filterwarnings('ignore',category=OptimizeWarning)
    res=linprog(np.r_[np.zeros(r),-1.0],A_ub=A,b_ub=b/2**26,bounds=(None,None),method='highs-ds',options={'threads':1,'parallel':False,'dual_feasibility_tolerance':1e-8,'primal_feasibility_tolerance':1e-8})
   assert res.success,res.message
   bound=-res.fun*2**26
   d=np.rint(res.x[:-1]*2**26).astype(np.int64)
   n=sep(d,int(bound)-48)
   if n==0 or (early and bound < -200):
    meta.update(steps=step+1,cuts=len(ix),upper=bound,complete=(n==0),margin=int(low[0]),worst_x=int(low[1])+1,peak_rss=check())
    if verify:
     from fractions import Fraction as F
     # Recover an exact positive dual combination on the tight supporting rows.
     # Deltas are bounded to +-2^54 ticks (far beyond the explored near-dyadic regime)
     # only if the rational certificate needs adjustment. Normally exact cancellation.
     ids=np.flatnonzero(res.ineqlin.marginals < -1e-10)
     v=[F(float(z)).limit_denominator(10**9) for z in -res.ineqlin.marginals[ids]]
     nums=np.array(v,dtype=object)@A[ids]
     if not all(t==0 for t in nums[:-1]):
      from fractions import Fraction
      cols=A[ids].T.tolist()
      row=0;matrix=[list(map(Fraction,z))+[Fraction(j==r)] for j,z in enumerate(cols)]
      for j in range(len(ids)):
       pick=next(i for i in range(row,r+1) if matrix[i][j])
       matrix[pick],matrix[row]=matrix[row],matrix[pick]
       div=matrix[row][j];matrix[row]=[z/div for z in matrix[row]]
       for i in range(r+1):
        if i!=row and matrix[i][j]:
         co=matrix[i][j];matrix[i]=[x-co*y for x,y in zip(matrix[i],matrix[row])]
       row+=1
      v=[x[-1] for x in matrix[:row]]
      nums=np.array(v,dtype=object)@A[ids]
     assert all(x==0 for x in nums[:-1]) and all(x>0 for x in v)
     upper=sum(x*int(y) for x,y in zip(v,b[ids]))/nums[-1]
     meta.update(exact_upper=str(upper),support=[[int(ix[j%len(ix)])+1,1 if j<len(ix) else -1,str(t/nums[-1])] for j,t in zip(ids,v)])
     assert float(upper)+.01>=low[0]
    meta['rejected']=bool(bound<0)
    if low[0]>0:
     meta.update(charge=r/4*(.56*math.log2(2**64*r/(math.pi*int(low[0])))+5.3),delta=[0]*drop+d.tolist(),angles=[0]*drop+[int((1<<(j+28+drop))+u) for j,u in enumerate(d)])
    return meta
   add(n,72)
  raise RuntimeError('separation')
def series():
 for m in (8,9):
  for dd in (0,1):
   c=Spec(m=m,dd=dd,B=24-2*m+dd)
   for bins in (0,1):
    for mode,depth in [(0,0),(1,0),(2,3),(3,3),(3,23-m),(3,24-m)]:
     yield replace(c,bins=bins,mode=mode,depth=depth)
    yield replace(c,bins=bins,ho=0)
   for g in (5,6):
    yield replace(c,mode=4,g1=g,route=2,tail=1,ho=2)
    if dd:yield replace(c,mode=5,g1=g,route=2,tail=1,ho=2,r1=0)
def sweep(test,series,name):
 with open(name+'.jsonl','w') as stream:
  for i,spec in enumerate(series):
   a=test.run(spec)
   a['lp']=[test.lp(r) for r in (33,32)]
   print(i,'CD'[spec.dd],spec.m,spec.mode,spec.bins,spec.depth,spec.ho,spec.g1,test.s.tolist(),[(round(e['upper']),e['margin'],e['steps']) for e in a['lp']],check(),flush=True)
   stream.write(json.dumps(a)+'\n');stream.flush()
if __name__=='__main__':sweep(Test(),series(),'survey')



