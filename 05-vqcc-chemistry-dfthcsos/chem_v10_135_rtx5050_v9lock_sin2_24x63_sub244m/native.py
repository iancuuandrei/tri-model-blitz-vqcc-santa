# Modified for #113 portable execution. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V1-APEX contributors
# Modified by V2, V5 and V7 APEX contributors. Extracted by #106 from #101.
import torch as t, ctypes as ct, os
from pathlib import Path
CUDA_SRC = r"""
#define D 2926
#define N 76
#define E 75
extern "C" __global__ void products(const double* u,const double* z,const int* tie,
 const int* ij,float* p,float* dp,int rows) {
 int d=blockIdx.x*blockDim.x+threadIdx.x, i=blockIdx.y;
 if(d>=D || i>=rows)return;
 int a=ij[d], b=ij[D+d], r=tie[i]*N;
 double s=a==b?1.:1.4142135623730951;
 double now=u[r+a]*u[r+b], old=z[r+a]*z[r+b];
 p[i*D+d]=(float)(now*s);
 dp[i*D+d]=(float)((now-old)*s);
}
extern "C" __global__ void pull(const double* u,const float* g,const int* idx,
 const int* rev,double* du,int count){
 int r=blockIdx.x, p=blockIdx.y, j=threadIdx.x, lane=j&31;
 const int* ids=rev+4*r;
 float acc=0;
 for(int k=j;k<N;k+=32){
    int d=idx[p*N+k];
    float q=0;
    #pragma unroll
    for(int s=0;s<4;s++){int a=ids[s];if(a>=0)q+=g[a*D+d];}
    acc+=q*(float)u[r*N+k]*(k==p?2.f:1.41421356237f);
 }
 for(int stride=16;stride;stride/=2)acc+=__shfl_down_sync(0xffffffff,acc,stride);
 if(!lane)du[r*N+p]=acc;
}
extern "C" __global__ void reduce_rows(const float* z,const int* rev,float* out){
 int d=blockIdx.x*blockDim.x+threadIdx.x;
 if(d>=D)return;
 int i=blockIdx.y;
 float sum=0;
 #pragma unroll
 for(int j=0;j<4;j++){int r=rev[i*4+j]; if(r>=0)sum+=z[r*D+d];}
 out[i*D+d]=sum;
}
extern "C" __global__ void anchor_residual(const double* e0,const float* x,float* res,double* v) {
 __shared__ float tile[32][33];
 __shared__ double sums[8];
 int i=blockIdx.y*32, j=blockIdx.x*32, a=threadIdx.x, b=threadIdx.y;
 #pragma unroll
 for(int c=b;c<32;c+=8)
    tile[c][a]=(j+c<D && i+a<D)?x[(j+c)*D+i+a]:0;
 __syncthreads();
 double s=0;
 #pragma unroll
 for(int c=b;c<32;c+=8){
    if(i+c<D && j+a<D){
        int k=(i+c)*D+j+a;
        double e=e0[k]+(double)x[k]+(double)tile[a][c];
        res[k]=(float)e;
        s+=e*e;
    }
 }
 for(int stride=16;stride;stride/=2)s+=__shfl_down_sync(0xffffffff,s,stride);
 if(!a)sums[b]=s;
 __syncthreads();
 if(!a && !b){double tot=0; for(int k=0;k<8;k++)tot+=sums[k];v[blockIdx.y*gridDim.x+blockIdx.x]=tot;}
}
// The ordered tree is levelized once. One CTA per orbital direction, with
// FP64 rotations, amplitudes, and the exact reverse product of Jacobians.
extern "C" __global__ void chart(const double* th,const int* edges,const int* levels,
 double* u,double* amp,double* cs,double* sn,int depth){
 __shared__ double v[N];
 int r=blockIdx.x, k=threadIdx.x, t=r*E+k;
 if(k<N)v[k]=k==0;
 double c=0,s=0;
 if(k<E){sincos(th[t],&s,&c);cs[t]=c;sn[t]=s;}
 __syncthreads();
 for(int d=0;d<depth;d++){
   if(k<E && levels[k]==d){
      int a=edges[k*2],b=edges[k*2+1];
      double h=v[a];amp[t]=h;v[a]=c*h;v[b]=s*h;
   }
   __syncthreads();
 }
 if(k<N)u[r*N+k]=v[k];
}
extern "C" __global__ void chart_pull(const double* du,const int* edges,const int* levels,
 const double* amp,const double* cs,const double* sn,double* out,int depth){
 __shared__ double v[N];
 int r=blockIdx.x, k=threadIdx.x, t=r*E+k;
 if(k<N)v[k]=du[r*N+k];
 __syncthreads();
 for(int d=depth-1;d>=0;d--){
    if(k<E && levels[k]==d){
      int a=edges[k*2],b=edges[k*2+1];
      double x=v[a],y=v[b],c=cs[t],s=sn[t];
      out[t]=amp[t]*(c*y-s*x);
      v[a]=c*x+s*y;
    }
    __syncthreads();
 }
}
"""

class Native:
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
        assert_ok(rtc.nvrtcCreateProgram(ct.byref(prog),CUDA_SRC.encode(),b"apex.cu",0,None,None))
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
        assert_ok(rtc.nvrtcGetCUBINSize(prog,ct.byref(size)))
        binary=ct.create_string_buffer(size.value)
        assert_ok(rtc.nvrtcGetCUBIN(prog,binary))
        assert_ok(rtc.nvrtcDestroyProgram(ct.byref(prog)))
        self.module=ct.c_void_p()
        assert_ok(self.drv.cuModuleLoadData(ct.byref(self.module),binary))
        self.functions={}
        for name in ("products","pull","reduce_rows","anchor_residual","chart","chart_pull"):
            fn=ct.c_void_p()
            assert_ok(self.drv.cuModuleGetFunction(ct.byref(fn),self.module,name.encode()))
            self.functions[name]=fn

    def __call__(self,name,grid,block,*args):
        buf=[ct.c_int(a) if isinstance(a,int) else ct.c_void_p(a.data_ptr()) for a in args]
        ptrs=(ct.c_void_p*len(args))(*(ct.addressof(a) for a in buf))
        stream=ct.c_void_p(t.cuda.current_stream().cuda_stream)
        assert_ok(self.drv.cuLaunchKernel(self.functions[name],*grid,1,*block,1,0,stream,ptrs,None))

def assert_ok(code):
    if code:
        raise RuntimeError(f"CUDA error {code}")


