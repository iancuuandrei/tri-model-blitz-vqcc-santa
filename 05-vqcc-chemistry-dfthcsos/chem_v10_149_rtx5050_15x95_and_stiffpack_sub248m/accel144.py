# SPDX-License-Identifier: Apache-2.0
"""FP64 price-only CUDA port of the five-word trellis. Check against #98 before enabling."""
import engine144 as eng, numpy as np, ctypes as ct, functools, sys
from pathlib import Path
import codes,ten96,project96,bank_solver82 as bank
from engine144 import t,HERE
P=ct.c_void_p
@functools.lru_cache(None)
def kernel():
 rt=ct.CDLL(str(Path(t.__file__).parent/'lib'/'nvrtc64_120_0.dll'))
 driver=ct.WinDLL('nvcuda.dll')
 opt=(ct.c_char_p*2)(b'--gpu-architecture=sm_120',b'--fmad=false')
 prog=P()
 def check(n):
    if n:raise RuntimeError('CUDA code %d'%n)
 check(rt.nvrtcCreateProgram(ct.byref(prog),(HERE/'dp144.cu').read_bytes()+(HERE/'coset144.cu').read_bytes(),b'dp144.cu',0,None,None))
 check(rt.nvrtcCompileProgram(prog,2,opt))
 n=ct.c_size_t()
 check(rt.nvrtcGetCUBINSize(prog,ct.byref(n)))
 code=ct.create_string_buffer(n.value)
 check(rt.nvrtcGetCUBIN(prog,code))
 check(rt.nvrtcDestroyProgram(ct.byref(prog)))
 module=P();check(driver.cuModuleLoadData(ct.byref(module),code))
 def func(name):
    f=P();check(driver.cuModuleGetFunction(ct.byref(f),module,name))
    if name==b'dp5':check(driver.cuFuncSetAttribute(f,8,65536))
    def call(grid,rows,mem,*args):
        ls=[P(a.data_ptr()) if isinstance(a,t.Tensor) else (P() if a is None else ct.c_int(a)) for a in args]
        v=(P*len(ls))(*(ct.addressof(a) for a in ls))
        check(driver.cuLaunchKernel(f,grid,rows,1,256,1,1,mem,P(t.cuda.current_stream().cuda_stream),v,None))
    return call
 return func(b'dp5'),func(b'stage'),func(b'values'),func(b'bestquad')
def tensor(x,dtype):
 return t.as_tensor(np.ascontiguousarray(x,dtype),device='cuda')
def compute(cost,lut,S,goal=None):
 n=len(cost);c=tensor(cost,'f8');l=tensor(lut,'i4')
 price=t.empty((n,S),dtype=t.float64,device='cuda')
 dp,stage=kernel()[:2]
 if S<=4096:
    z=None if goal is None else t.empty((n,5,S),device='cuda',dtype=t.int32)
    dp(n,1,S*16,c,l,price,z,S)
    if goal is not None:
        ids=tensor(goal,'i8')
        row=t.arange(n,device='cuda')
        sel=price[row,ids].cpu().numpy()
        ans=[]
        for j in range(4,-1,-1):
            b=z[row,j,ids].long()
            ans.append(b)
            ids=ids^l[j,b]
        w=t.stack(ans[::-1],axis=1).cpu().numpy()
        return (w^((w&32)<<1)).astype('u1'),sel
 else:
    assert goal is None
    price.fill_(1e100);price[:,0]=0
    other=t.empty_like(price)
    for j in range(5):stage(S//256,n,0,c,l,price,other,S,j);price,other=other,price
 return price.cpu().numpy()
orig=ten96.solve;legacy=bank.prices
def solve(q,g,h,P,k,goals=None,radius=6,floor=.03):
 if q.shape[1]!=5 or radius!=63 or (goals is not None and k>12):return orig(q,g,h,P,k,goals,radius,floor)
 delta=bank.signed(np.arange(64))-bank.signed(q)[...,None]
 base=h[...,None]*delta*delta
 cost=base+g[...,None]*delta
 if floor>=0:cost=np.maximum(cost,base*floor)
 ans=compute(cost,codes.lookup(P),1<<k,goals)
 if goals is not None:assert np.array_equal(codes.parity(ans[0],P),goals)
 return ans
def prices(cost,P,return_words=True):
 if return_words:return legacy(cost,P,return_words)
 return compute(cost,bank._lookup(P),1<<(30-len(P))),None
@functools.lru_cache(None)
def install():
 import chain
 rng=np.random.default_rng(42)
 for k in (8,10,12):
    p=chain.basis(11,k);q=(rng.integers(-32,32,(23,5))%128).astype('u1');g=rng.normal(size=q.shape);h=rng.random(q.shape)
    for dest in (None,rng.integers(0,1<<k,len(q),dtype='u2')):
        a=orig(q,g,h,p,k,dest,63,.02);b=solve(q,g,h,p,k,dest,63,.02)
        x,y=(a,b) if dest is None else (a[1],b[1])
        print('trellis test',k,dest is None,abs(x-y).max(),flush=True)
        assert np.allclose(x,y,atol=2e-13,rtol=2e-14)
 c=rng.random((8,5,64))
 assert np.array_equal(prices(c,project96.GP,False)[0],legacy(c,project96.GP,False)[0])
 bank.prices=prices
 for m in list(sys.modules.values()):
    if getattr(m,'__dict__',{}).get('solve') is orig:m.solve=solve
 eng.stats('DP matched CPU')


