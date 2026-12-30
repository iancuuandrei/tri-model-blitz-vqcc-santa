# Modified #164: use #146 portable NVRTC loader on both Linux and Windows.
import os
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
        # Only the driver and NVRTC distributed with CUDA/PyTorch are needed.
        lib = Path(t.__file__).parent/"lib"
        if os.name=="nt":
            self.rtc=ct.CDLL(str(next(lib.glob("nvrtc64_*_0.dll"))))
            self.drv=ct.WinDLL("nvcuda.dll")
        else:
            major=t.version.cuda.split('.')[0]
            choices=[f'libnvrtc.so.{major}','libnvrtc.so']
            for folder in (lib.parent.parent/'nvidia/cuda_nvrtc/lib',lib.parent.parent/'nvidia/cu13/lib',Path('/usr/local/cuda/lib64')):
                choices.extend(str(f) for f in folder.glob('libnvrtc.so*'))
            for name in choices:
                try:
                    self.rtc=ct.CDLL(name)
                    break
                except OSError:pass
            else:raise RuntimeError('Install NVRTC matching the PyTorch CUDA major version')
            self.drv=ct.CDLL("libcuda.so.1")
        rtc=self.rtc
        prog=ct.c_void_p()
        check(rtc.nvrtcCreateProgram(ct.byref(prog),code.encode(),b"apex.cu",0,None,None))
        arch="".join(map(str,t.cuda.get_device_capability()))
        opts=(ct.c_char_p*2)(("-arch=sm_"+arch).encode(),b"--std=c++17")
        status=rtc.nvrtcCompileProgram(prog,2,opts)
        if status:
            size=ct.c_size_t()
            rtc.nvrtcGetProgramLogSize(prog,ct.byref(size))
            message=ct.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(prog,message)
            raise RuntimeError(message.value.decode())
        size=ct.c_size_t()
        check(rtc.nvrtcGetCUBINSize(prog,ct.byref(size)))
        binary=ct.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(prog,binary))
        check(rtc.nvrtcDestroyProgram(ct.byref(prog)))
        self.module=ct.c_void_p()
        check(self.drv.cuModuleLoadData(ct.byref(self.module),binary))
        self.functions={}
        for name in ("adj","diff"):
            fn=ct.c_void_p()
            check(self.drv.cuModuleGetFunction(ct.byref(fn),self.module,name.encode()))
            self.functions[name]=fn

    def __call__(self,name,u,x,index,out):
        args=[ptr(v.data_ptr()) for v in (u,x,index,out)]
        params=(ptr*4)(*(ct.addressof(a) for a in args))
        grid,xthreads,ythreads=(12,256,1) if name=='diff' else (10,32,8)
        check(self.drv.cuLaunchKernel(self.functions[name],grid,u.numel()//76,1,xthreads,ythreads,1,0,
              ptr(t.cuda.current_stream().cuda_stream),params,None))
        return out


