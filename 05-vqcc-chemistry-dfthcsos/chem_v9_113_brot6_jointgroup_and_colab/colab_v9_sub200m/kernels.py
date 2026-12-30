# SPDX-License-Identifier: Apache-2.0
"""Two FP32 CUDA kernels for the packed projector differential and its adjoint."""
import ctypes as ct
from pathlib import Path
import torch as t
code=r'''
extern "C" __global__ void diff(const float* u,const float* h,const int* ij,float* z){
    int l=blockIdx.x*256+threadIdx.x, r=blockIdx.y;
    if(l>=2926)return;
    int a=ij[l],i=a/76,j=a%76;
    u+=r*76; h+=r*76;
    z[r*2926+l]=(i==j?1.0f:1.41421356237f)*(u[i]*h[j]+u[j]*h[i]);
}
extern "C" __global__ void adj(const float* u,const float* g,const int* k,float* out){
    int r=blockIdx.y, i=blockIdx.x*8+threadIdx.y, lane=threadIdx.x;
    if(i>=76)return;
    float sum=0;
    for(int j=lane;j<76;j+=32)
        sum+=u[76*r+j]*g[r*2926+k[i*76+j]]*(i==j?2.0f:1.41421356237f);
    for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(!lane)out[r*76+i]=sum;
}
'''
ptr=ct.c_void_p
def check(code):
    if code: raise RuntimeError(f'CUDA status {code}')
class Kernels:
    """Linux CUDA via CuPy NVRTC on the active torch stream. The portable
    implementation is also used for differential tests and CPU smoke tests."""
    def __init__(self,native=True):
        self.cp=None
        if native and t.cuda.is_available():
            try:
                import cupy as cp
                self.functions={k:cp.RawKernel(code,k) for k in ('diff','adj')}
                for op in self.functions.values():op.compile()
                self.cp=cp
            except Exception as exc:
                import warnings
                warnings.warn('NVRTC unavailable, using PyTorch projector ops: '+str(exc))
    def __call__(self,name,u,x,index,out):
        if self.cp is not None:
            cp=self.cp
            args=(u,x,index,out)
            if not all(a.is_cuda and a.is_contiguous() for a in args) or (
                u.dtype!=t.float32 or x.dtype!=t.float32 or index.dtype!=t.int32 or out.dtype!=t.float32
            ):raise ValueError('kernel requires contiguous CUDA FP32 tensors and int32 index')
            grid,block=((12,u.numel()//76),(256,)) if name=='diff' else ((10,u.numel()//76),(32,8))
            with cp.cuda.ExternalStream(t.cuda.current_stream().cuda_stream):
                self.functions[name](grid,block,tuple(cp.asarray(a) for a in args))
        elif name=='diff':
            i=index.long()//76;j=index.long()%76
            out.copy_((u[...,i]*x[...,j]+u[...,j]*x[...,i])*t.where(i==j,1.,2.).to(u).sqrt())
        elif name=='adj':
            # Packed gradients are pulled back through symmetric off-diagonals.
            d=t.eye(76,device=x.device,dtype=x.dtype)
            a=x[...,index.long()]*(2*d+2**.5*(1-d))
            out.copy_((a@u.unsqueeze(-1)).squeeze(-1))
        else:raise KeyError(name)
        return out
