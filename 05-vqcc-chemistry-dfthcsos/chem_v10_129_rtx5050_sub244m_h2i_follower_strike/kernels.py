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
    def __init__(self):
        folder=Path(t.__file__).parent/'lib'
        lib=ct.CDLL(str(next(p for p in folder.glob('nvrtc64_*.dll') if 'alt' not in p.name)))
        p=ptr()
        check(lib.nvrtcCreateProgram(ct.byref(p),code.encode(),b'proj.cu',0,None,None))
        opts=(ct.c_char_p*1)(b'--gpu-architecture=sm_120')
        if lib.nvrtcCompileProgram(p,1,opts):
            out=ct.create_string_buffer(16384)
            lib.nvrtcGetProgramLog(p,out)
            raise RuntimeError(out.value)
        n=ct.c_size_t()
        check(lib.nvrtcGetCUBINSize(p,ct.byref(n)))
        cubin=ct.create_string_buffer(n.value)
        check(lib.nvrtcGetCUBIN(p,cubin))
        check(lib.nvrtcDestroyProgram(ct.byref(p)))
        self.driver=d=ct.WinDLL("nvcuda")
        self.module=ptr()
        check(d.cuModuleLoadData(ct.byref(self.module),cubin))
        self.functions={}
        for name in ('adj','diff'):
            self.functions[name]=f=ptr()
            check(d.cuModuleGetFunction(ct.byref(f),self.module,name.encode()))
    def __call__(self,name,u,x,index,out):
        args=[ptr(v.data_ptr()) for v in (u,x,index,out)]
        params=(ptr*4)(*(ct.addressof(a) for a in args))
        grid,xthreads,ythreads=(12,256,1) if name=='diff' else (10,32,8)
        check(self.driver.cuLaunchKernel(self.functions[name],grid,u.numel()//76,1,xthreads,ythreads,1,0,
              ptr(t.cuda.current_stream().cuda_stream),params,None))
        return out

