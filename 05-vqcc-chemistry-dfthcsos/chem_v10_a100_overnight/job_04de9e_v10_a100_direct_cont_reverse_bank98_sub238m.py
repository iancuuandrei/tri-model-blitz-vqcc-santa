# SPDX-License-Identifier: Apache-2.0
"""FeMoCo76o113e / queue 04dc v2.

#154 adds exact trace-E2 commuting tree selection, #150 mixed-plane leaders,
fixed-prefix placement, and revised projection tables. Apache-2.0. Run with python3 -u, optional --backup CHECKPOINT_ROOT.

#151 Linux adaptation of the locally supplied Apache-2.0 APEX/TITAN
#78/#82/#83/#92-98, #106/#113, #140/#143/#144 and #147 solvers.
Copyright 2026 V2-APEX contributors and subsequent APEX contributors.
Changes include partial banks, constrained low tags, independent replay,
strict precision, ranking, immutable checkpoints and restart verification.
Licensed under the Apache License, Version 2.0, available at
https://www.apache.org/licenses/LICENSE-2.0 . Distributed AS IS without
warranties or conditions of any kind. The queue's existing V9 engine,
official math package and molecular inputs are external, read-only inputs.
No compiler or circuit score is implied by a chemistry pass.
"""
from __future__ import annotations

import os
import sys
os.environ["TITAN_TF32"] = "0"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"
if "--cpu" in sys.argv or "--smoke" in sys.argv or "--math-host" in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import argparse
import concurrent.futures
import ctypes as ct
import hashlib
import itertools
import json
import math
import shutil
import subprocess
import tempfile
import time
import traceback
import uuid
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

if os.name == 'nt':
    # Cap only the current CPU process, before any scientific imports.
    kernel32 = ct.WinDLL("kernel32", use_last_error=True)
    if not kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1), ct.c_size_t(2**20),
                                              ct.c_size_t(210_000_000), 4):
        raise ct.WinError(ct.get_last_error())

import numpy as np
from scipy.optimize import minimize, linear_sum_assignment

SELF = Path(__file__).resolve()
HERE = SELF.parent
ENGINE = Path("/content/titan_7bbe6381f300/colab_v9_sub200m")
DRIVE = Path("/content/drive/MyDrive/vqcc_chem_colab_v9_sub200m/checkpoints/7bbe6381f300")
RUN = "V10_job04de9e_direct_cont_reverse_bank98_sub238m"
SOURCES = ("V10_job04dj_oneshot_gauged_mixed_sub235m",
           "V10_job04dh5_bank98_repaired_sub230m",
           "V10_job04dh_lowC_b95_b111_sub225m",
           "V10_job04dea_sub230m_progressive_fb2_b95_b111_b127",
           "V10_job04de9b_fixed_local_coset_already_passing",
           "V10_job04de9_gentle_m25_m20_fb2_sub235m",
           "V10_job04db_strict_fp32_sub243m",
           "V10_job04c_deep_b111_b127_b95")
# Unit costs from price_table_v143.json. Exact keys are A, not H16.
PRICE_SOURCE = "90ee0d4a29a70168207990a95ae0bbcca2ecfcc21264282874a21eaf8f9ffde3"
PRICE_SOURCES = {'v143': '90ee0d4a29a70168207990a95ae0bbcca2ecfcc21264282874a21eaf8f9ffde3', 'v150': 'e83819a19f1adfe878b7b03687d3dd8ab1a2c5009d4d7b7106e88f622a4480ce'}
UNITS = {
    1219: {'B0': 254.0, 'B1_dense': 245.0, 'L15_m20': 198.0, 'L15_m16': 175.0, 'L14_m20': 191.0, 'L14_m16': 167.0, 'L13_m20': 183.0, 'L13_m16': 160.0, 'L12_m16': 152.0, 'L15_m24': 215.0, 'L15_m22': 203.0},
    1297: {'B0': 259.0, 'B1_dense': 252.0, 'L15_m20': 215.0, 'L15_m16': 189.0, 'L14_m20': 207.0, 'L14_m16': 180.0, 'L13_m20': 196.0, 'L13_m16': 172.0, 'L12_m16': 163.0, 'L15_m24': 236.0, 'L15_m22': 227.0},
    1311: {'B0': 259.0, 'B1_dense': 252.0, 'L15_m20': 215.0, 'L15_m16': 189.0, 'L14_m20': 207.0, 'L14_m16': 180.0, 'L13_m20': 196.0, 'L13_m16': 172.0, 'L12_m16': 163.0, 'L15_m30': 252.0, 'L15_m28': 244.0, 'L15_m26': 238.0, 'L15_m24': 236.0, 'L15_m22': 227.0, 'L14_m30': 259.0, 'L14_m28': 244.0, 'L14_m26': 242.0, 'L14_m24': 230.0, 'L14_m22': 218.0, 'L13_m30': 251.0, 'L13_m28': 239.0, 'L13_m26': 228.0, 'L13_m24': 217.0, 'L13_m22': 209.0, 'L12_m30': 236.0, 'L12_m28': 225.0, 'L12_m26': 215.0, 'L12_m24': 206.0, 'L12_m22': 197.0},
    1406: {'B0': 271.0, 'B1_dense': 263.0, 'L15_m20': 221.0, 'L15_m16': 195.0, 'L14_m20': 213.0, 'L14_m16': 187.0, 'L13_m20': 202.0, 'L13_m16': 179.0, 'L12_m16': 169.0, 'L15_m30': 263.0, 'L15_m28': 256.0, 'L15_m26': 254.0, 'L15_m24': 248.0, 'L15_m22': 233.0, 'L14_m30': 264.0, 'L14_m28': 256.0, 'L14_m26': 248.0, 'L14_m24': 237.0, 'L14_m22': 228.0, 'L13_m30': 257.0, 'L13_m28': 245.0, 'L13_m26': 234.0, 'L13_m24': 226.0, 'L13_m22': 215.0, 'L12_m30': 242.0, 'L12_m28': 231.0, 'L12_m26': 221.0, 'L12_m24': 213.0, 'L12_m22': 203.0},
    1408: {'B0': 272.0, 'B1_dense': 262.0, 'L15_m20': 221.0, 'L15_m16': 195.0, 'L14_m20': 213.0, 'L14_m16': 187.0, 'L13_m20': 202.0, 'L13_m16': 179.0, 'L12_m16': 169.0, 'L15_m30': 262.0, 'L15_m28': 256.0, 'L15_m26': 255.0, 'L15_m24': 248.0, 'L15_m22': 233.0, 'L14_m30': 263.0, 'L14_m28': 256.0, 'L14_m26': 248.0, 'L14_m24': 237.0, 'L14_m22': 229.0, 'L13_m30': 257.0, 'L13_m28': 246.0, 'L13_m26': 234.0, 'L13_m24': 226.0, 'L13_m22': 215.0, 'L12_m30': 242.0, 'L12_m28': 232.0, 'L12_m26': 221.0, 'L12_m24': 213.0, 'L12_m22': 203.0},
    1473: {'B0': 278.0, 'B1_dense': 270.0, 'L15_m20': 225.0, 'L15_m16': 203.0, 'L14_m20': 219.0, 'L14_m16': 194.0, 'L13_m20': 208.0, 'L13_m16': 185.0, 'L12_m16': 176.0, 'L15_m30': 270.0, 'L15_m28': 268.0, 'L15_m26': 266.0, 'L15_m24': 254.0, 'L15_m22': 239.0, 'L14_m30': 275.0, 'L14_m28': 265.0, 'L14_m26': 252.0, 'L14_m24': 243.0, 'L14_m22': 233.0, 'L13_m30': 261.0, 'L13_m28': 251.0, 'L13_m26': 238.0, 'L13_m24': 234.0, 'L13_m22': 222.0, 'L12_m30': 246.0, 'L12_m28': 237.0, 'L12_m26': 225.0, 'L12_m24': 219.0, 'L12_m22': 209.0},
    1501: {'B0': 286.0, 'B1_dense': 278.0, 'L15_m20': 238.0, 'L15_m16': 207.0, 'L14_m20': 227.0, 'L14_m16': 198.0, 'L13_m20': 215.0, 'L13_m16': 192.0, 'L12_m16': 183.0, 'L15_m30': 277.0, 'L15_m28': 272.0, 'L15_m26': 271.0, 'L15_m24': 261.0, 'L15_m22': 247.0, 'L14_m30': 278.0, 'L14_m28': 272.0, 'L14_m26': 262.0, 'L14_m24': 253.0, 'L14_m22': 242.0, 'L13_m30': 269.0, 'L13_m28': 257.0, 'L13_m26': 246.0, 'L13_m24': 241.0, 'L13_m22': 228.0, 'L12_m30': 253.0, 'L12_m28': 244.0, 'L12_m26': 235.0, 'L12_m24': 225.0, 'L12_m22': 215.0},
}
N = 76
STEP = np.pi / 64
LIB = None
GPU = None

def strict_gpu():
    global GPU
    if os.environ["TITAN_TF32"] != "0":
        raise RuntimeError("TF32 environment changed")
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("strict matmul/cuDNN mode unavailable")
    torch.set_num_threads(1)
    GPU = torch
    os.environ["COUPLED_GPU"] = "1"

def rss():
    if os.name == "nt":
        counters = (ct.c_size_t * 11)()
        if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), counters, ct.sizeof(counters)):
            raise ct.WinError()
        return int(counters[1])
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

def require(ok, message):
    if not ok:
        raise ValueError(message)

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def say(*items):
    print(time.strftime('%H:%M:%S', time.gmtime()), *items, flush=True)

def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.part')
    try:
        with tmp.open('xb') as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def write_json(path, obj):
    data = (json.dumps(obj, indent=2, allow_nan=False, sort_keys=True)+'\n').encode()
    atomic(path, lambda f: f.write(data))

def transfer(src, dest):
    if src == dest:
        return
    expected = sha(src)
    for i in range(4):
        try:
            if not dest.is_file() or sha(dest) != expected:
                with src.open('rb') as stream:
                    atomic(dest, lambda out: shutil.copyfileobj(stream, out))
            if sha(dest) != expected:
                raise IOError("failed readback "+str(dest))
            return
        except OSError:
            if i == 3:
                raise
            time.sleep(2**i)

def json_at(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def bind(lib):
    global LIB
    LIB = ct.CDLL(str(lib))
    i,p,d = ct.c_int, ct.c_void_p, ct.c_double
    signatures = {
        "conditional98": (None, [i]+[p]*5),
        "coset93": (d, [i,i]+[p]*4),
        "price98": (d, [i]*4+[p]*3+[d]*3+[i]),
        "five": (None,[i,i]+[p]*4),
        "assign_chains": (None,[i]*5+[p]*4),
        "tag_costs": (None,[i]*6+[p]*3),
        "quad93": (d,[i]*5+[p]*4),
        "ten": (i,[i,i]+[p]*7+[i,d]),
    }
    for name,(result,args) in signatures.items():
        fn = getattr(LIB,name)
        fn.restype,fn.argtypes = result,args
    return list(signatures)

def build(folder):
    import resource
    folder.mkdir(parents=True,exist_ok=True)
    source = folder/'kernels.cpp'
    target = folder/'kernels.so'
    atomic(source,lambda f:f.write(CPP.encode()))
    cmd = ["g++","-O3","-shared","-fPIC","-std=c++17",str(source),"-o",str(target)]
    subprocess.run(cmd, check=True, env=dict(os.environ,TMPDIR=str(folder)))
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
    return dict(command=cmd,source_sha256=sha(source),sha256=sha(target),exports=bind(target),
                peak_children_bytes=peak,compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                returncode=0)

CPP = r'''
// bank98.cpp from #144, adapted for Linux by #151
// SPDX-License-Identifier: Apache-2.0
// Conditional local model for a legal displacement at a five-lane XOR transition.
#include <cstdint>
#include <algorithm>
#include <cmath>
extern "C" void conditional98(int n,const uint8_t* in,const double* g,const double* h,float* out,uint8_t* roots) {
    for(int i=0;i<n;++i)for(int j=0;j<5;++j){
        int l=i*10+j,r=l+5;
        int a=((in[l]+32)&63)-32,b=((in[r]+32)&63)-32;
        double f[64],v[64];
        for(int p=0;p<64;++p){
            double x=((p+32)&63)-32-a, y=((p+32)&63)-32-b;
            f[p]=x*(g[l]+h[l]*x);v[p]=y*(g[r]+h[r]*y);
        }
        int offset=(5*i+j)*64;
        double mn=0;
        for(int t=0;t<64;++t){
            int best=0;double val=1e100;
            for(int p=0;p<64;++p){
                double x=f[p]+v[p^t];
                if(x<val){val=x;best=p;}
            }
            mn=std::min(val,mn);
            roots[offset+t]=best;out[offset+t]=float(val);
        }
        for(int t=0;t<64;++t)out[offset+t]=std::max(0.f,out[offset+t]-float(mn));
    }
}

// coset93.cpp from #144, adapted for Linux by #151
// SPDX-License-Identifier: Apache-2.0
// Solve a four-address check conditional on a common 14-bit syndrome.
// Each row has 65536 allowed values. Keep a short list on three rows
// and eliminate the fourth exactly, cycling which row is eliminated.
// Enumeration is bounded and does not prove global optimality.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <numeric>
using namespace std;
using U=uint32_t;
struct Entry{float bill;int index;bool operator<(const Entry &b)const{return bill<b.bill;}};
constexpr int S=65536;
inline float value(U x,const float* f){
    return f[x&63]+f[64+((x>>6)&63)]+f[128+((x>>12)&63)]+f[192+((x>>18)&63)]+f[256+((x>>24)&63)];
}
extern "C" double coset93(int count,int shortlist,const float* price,const U* codes,
        const U* base,U* out){
    vector<float> storage(4*S);
    vector<Entry> values(4*(shortlist+1));
    float incumbent=1.e30f;
    const int quad[3][4]={{0,1,8,9},{2,3,10,11},{4,5,12,13}};
    for(int s=0;s<count;s++){
        float total=0;
        U pick[16]={};
        for(int r:{6,7,14,15}){
            const float* p=price+320*r;float best=1.e30f;U z=0;
            for(int i=0;i<S;i++){
                U x=codes[i]^base[s];
                float t=value(x,p);
                if(t<best){best=t;z=x;}
            }
            total+=best;pick[r]=z;
        }
        for(const auto &q:quad){
            if(total>=incumbent)break;
            float* b[4];Entry* e[4];
            for(int j=0;j<4;j++){
                b[j]=storage.data()+j*S;
                e[j]=values.data()+j*(shortlist+1);
                const float* p=price+320*q[j];
                float* f=b[j];Entry* h=e[j];
                float high=1.e30f;
                for(int i=0;i<S;i++){
                    U x=codes[i]^base[s];float t=value(x,p);
                    f[i]=t;
                    if(i<shortlist){
                        h[i]={t,i};
                        if(i==shortlist-1){make_heap(h,h+shortlist);high=h[0].bill;}
                    }else if(t<high){
                        pop_heap(h,h+shortlist);h[shortlist-1]={t,i};push_heap(h,h+shortlist);
                        high=h[0].bill;
                    }
                }
                sort_heap(h,h+shortlist);
            }
            float best=1.e30f;
            for(int d=0;d<4;d++){
                int a=(d+1)&3,c=(d+2)&3,g=(d+3)&3;
                for(int i=0;i<shortlist;i++){
                    if(e[a][i].bill+e[c][0].bill+e[g][0].bill+e[d][0].bill>=best)break;
                    for(int j=0;j<shortlist;j++){
                        float ij=e[a][i].bill+e[c][j].bill;
                        if(ij+e[g][0].bill+e[d][0].bill>=best)break;
                        int y=e[a][i].index^e[c][j].index;
                        for(int k=0;k<shortlist;k++){
                            float v=ij+e[g][k].bill;
                            if(v+e[d][0].bill>=best)break;
                            int x=y^e[g][k].index;
                            v+=b[d][x];
                            if(v<best){
                                best=v;
                                pick[q[d]]=codes[x]^base[s];pick[q[a]]=codes[e[a][i].index]^base[s];
                                pick[q[c]]=codes[e[c][j].index]^base[s];pick[q[g]]=codes[e[g][k].index]^base[s];
                            }
                        }
                    }
                }
            }
            total+=best;
        }
        if(total<incumbent){incumbent=total;copy_n(pick,16,out);}
    }
    return incumbent;
}

// price98.cpp from #144, adapted for Linux by #151
// SPDX-License-Identifier: Apache-2.0
// Legal-rotation placement for the entire 15-batch grid, including the terminal pairs.
// The geometric costs guide a search only. The physical checks never use these estimates.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
static double fill_rate(double* p,int n,double k){
    for (int j=1;j<n;++j){
        double x=p[j]; int i=j;
        while(i>0 && p[i-1]>x){p[i]=p[i-1];--i;}
        p[i]=x;
    }
    int start=0,end=1;
    double sum=2*k+p[0];
    while(true){
        double level=sum/(end-start);
        if(end<n && level>p[end]){sum+=p[end++];continue;}
        if(end>start+1 && level>p[start]+12){sum-=12+p[start++];continue;}
        return exp2(level)*(end-start);
    }
}
extern "C" double price98(int n,int width,int k,int first,const double* h,const int* order,const double* weights,double omega,double local,double exponent,int stride){
    double total=0.;
    for(int i=0;i<n;i+=(i<76?1:stride)){
        const double* z=h+75*i;
        double v[25],p[25],l[5],r=0.;
        for(int j=0;j<width;++j)v[j]=z[order[j]];
        if(k<0){
            double soft=0,large=0;
            for(int j=0;j<5;++j){
                l[j]=min(v[j],v[j+5]);soft+=exp2(l[j]);
                large+=exp2((l[j]+min(v[j]+1.,v[j+5]+1.))*.5);
            }
            if(k==-1)r=omega*(fill_rate(l,5,14.)+2.25*soft);
            else r=local*(.7*fill_rate(l,5,22.)+.3*large*600.);
        }else{
            // Every pair of nodes must meet its relative syndrome. The complete chain
            // also has a total bit requirement after eliminating the common free label.
            for(int a=0;a<width;a+=5)for(int b=a+5;b<width;b+=5){
                int req=!a?first:k;
                for(int j=0;j<5;++j){p[j]=v[a+j];p[5+j]=v[b+j];l[j]=min(p[j],p[5+j]);}
                r=max(r,.64*fill_rate(p,10,req)+.36*fill_rate(l,5,req));
            }
            if(width>10){
                double joint=fill_rate(v,width,k*(width/5-2)+first);
                r=.72*max(r,joint)+.28*joint;
            }
        }
        total+=weights[i]*pow(r,exponent)*(i<76?1:stride);
    }
    return total;
}

// soft144.cpp from #144, adapted for Linux by #151
// SPDX-License-Identifier: Apache-2.0
// Exact, single-thread five-lane minimum cost for the #98 chemistry template.
// Process softly weighted words first. After each full feasible layer,
// skip choices whose independent lower bound already exceeds its worst price.
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cmath>
using namespace std;
extern "C" void five(int n,int k,const uint16_t *lut,const double *cost,double *dst,uint32_t *ans){
 int S=1<<k;
 vector<double> cur(S),nxt(S);
 vector<int> path(5*S);
 for(int r=0;r<n;r++){
    const double *c=cost+320*r;
    int which[5]={0,1,2,3,4};
    double span[5];
    for(int j=0;j<5;j++){
        auto p=minmax_element(c+64*j,c+64*j+64);
        span[j]=*p.second-*p.first;
    }
    sort(which,which+5,[&](int a,int b){return span[a]<span[b];});
    fill(cur.begin(),cur.end(),1e100);
    auto a=which[0], b=which[1];
    double mn0=1.e100;
    for(int x=0;x<64;x++)for(int y=0;y<64;y++){
        int id=lut[64*a+x]^lut[64*b+y];
        double d=c[64*a+x]+c[64*b+y];
        if(d<cur[id]){cur[id]=d;path[id]=(x<<(6*a))|(y<<(6*b));mn0=min(mn0,d);}
    }
    for(int j=2;j<5;j++){
        int ix=which[j];
        const double *f=c+64*ix;
        int order[64];
        for(int i=0;i<64;i++)order[i]=i;
        sort(order,order+64,[&](int x,int y){return f[x]<f[y];});
        int count=64;
        double maxold=*max_element(cur.begin(),cur.end());
        while(count>1&&mn0+f[order[count-1]]>maxold+f[order[0]])--count;
        if(!ans){
            for(int i=0;i<S;i++)nxt[i]=cur[i^lut[64*ix+order[0]]]+f[order[0]];
            for(int u=1;u<count;u++){
                double v=f[order[u]];int t=lut[64*ix+order[u]];
                for(int i=0;i<S;i++)nxt[i]=min(nxt[i],cur[i^t]+v);
            }
        }else{
            for(int i=0;i<S;i++){
                double d=1e100;int z=0;
                for(int u=0;u<count;u++){
                    int x=order[u];
                    double w=cur[i^lut[64*ix+x]]+f[x];
                    if(w<d){d=w;z=x;}
                    if(d<=mn0+f[x])break;
                }
                nxt[i]=d;path[j*S+i]=z;
            }
        }
        mn0+=f[order[0]];
        cur.swap(nxt);
    }
    copy_n(cur.data(),S,dst+r*S);
    if(ans)for(int i=0;i<S;i++){
        int id=i,z=0;
        for(int j=4;j>1;--j){
            int x=path[j*S+id];z|=(x<<(6*which[j]));id^=lut[64*which[j]+x];
        }
        ans[r*S+i]=z|path[id];
    }
 }
}

// tags144.cpp from #144, adapted for Linux by #151
// Astra 96. Exact min-plus pruning on tag retuning.
#include <numeric>
// SPDX-License-Identifier: Apache-2.0
// Deterministic row-wise syndrome elimination. Never materialize A x B x S x S.
#include <cstdint>
#include <limits>
#include <algorithm>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
// S is a power of two. Color is the local index of the actual high gauge
// at the destination slot. cost[color][source][node][s]. Min over the free
// initial syndrome, accumulating independent chains in costMatrix.
EXPORT void assign_chains(int n,int m,int S,int start,int stop,
     const float *cost,const int32_t *color,const uint16_t *tags,double *costMatrix){
    double sums[4096];
    for(int i=0;i<n;i++)for(int j=0;j<n;j++){
        const float *p=cost+((size_t)color[j]*n+i)*m*S;
        const uint16_t *lab=tags+j*m;
        std::fill_n(sums,S,0.);
        for(int k=start;k<stop;k++){
            const float *a=p+k*S;
            int b=lab[k];
            for(int t=0;t<S;t++)sums[t]+=a[t^b];
        }
        costMatrix[i*n+j]+=*std::min_element(sums,sums+S);
    }
}
// Output minimum cost per absolute tag on node, allowing the free syndrome
// to move with it. Other labels remain fixed. Prefix labels need not be zero.
EXPORT void tag_costs(int n,int m,int S,int start,int stop,int node,
     const float *cost,const uint16_t *tags,double *out){
    double sums[4096];
    for(int i=0;i<n;i++){
        const float *p=cost+(size_t)i*m*S;
        const uint16_t *lab=tags+i*m;
        std::fill_n(sums,S,0.);
        for(int k=start;k<stop;k++)if(k!=node){
            const float *a=p+k*S;
            int b=lab[k];
            for(int t=0;t<S;t++)sums[t]+=a[t^b];
        }
        const float *a=p+node*S;
        // A sorted lower bound is useful on wide codes. This is the exact min-plus XOR convolution.
        const float mn=*std::min_element(a,a+S);
        int order[4096];
        std::iota(order,order+S,0);
        std::sort(order,order+S,[&](int i,int j){return sums[i]<sums[j];});
        for(int b=0;b<S;b++){
            double best=1.e90;
            for(int j=0;j<S;j++){
                int t=order[j];
                if(sums[t]+double(mn)>=best)break;
                best=std::min(best,sums[t]+a[t^b]);
            }
            out[(size_t)i*S+b]=best;
        }
    }
}


// quad96.cpp from #144, adapted for Linux by #151
// Astra 96: exact per destination label prices, including both slots in one bank.
// SPDX-License-Identifier: Apache-2.0
// Same disjoint matching at every address. Price the L12 parity cycles
// with exact conditional two-word edit costs for one repair row per lane.
// Optional additional bank-specific prices come from a minimum-cost syndrome
// assignment. Unlike an adjacent chain there are no shared endpoint variables.
#include <cstdint>
#include <random>
#include <numeric>
#include <algorithm>
#include <vector>
using namespace std;
extern "C" double quad93(int n,int width,int b,int sweeps,int seed,int *perm,
    const int *d,const float *prices,const float *rank){
    int offsets[3][4]={{0,1,8,9},{2,3,10,11},{4,5,12,13}};
    int id[16]={0,0,1,1,2,2,-1,-1,0,0,1,1,2,2,-1,-1};
    auto group=[&](int i){return id[i%16]<0 || i/16>=n/16 ? -1 : (i/16)*3+id[i%16];};
    auto one=[&](int idx){
        if(idx<0) return 0.;
        auto rows=perm+idx/3*16;
        int *pick=offsets[idx%3];
        int x=rows[pick[0]]*width,y=rows[pick[1]]*width,z=rows[pick[2]]*width,t=rows[pick[3]]*width;
        double r=0;
        for(int j=0;j<width;j++,x++,y++,z++,t++){
            int u=d[x]^d[y]^d[z]^d[t];
            if(u) r+=min(min(prices[64*x+(u^d[x])],prices[64*y+(u^d[y])]),
                          min(prices[64*z+(u^d[z])],prices[64*t+(u^d[t])]));
        }
        return r;
    };
    vector<double> cur(3*(n/16));
    for(int k=0;k<int(cur.size());k++)cur[k]=one(k);
    mt19937 gen(seed);
    vector<int> idx(n);iota(idx.begin(),idx.end(),0);
    for(int sweep=0;sweep<sweeps;sweep++){
        shuffle(idx.begin(),idx.end(),gen);
        int changes=0;
        for(int i:idx){
            int st=i<76?0:76+(i-76)/b*b, end=i<76?76:st+b;
            int a=group(i),take=-1;
            double best=-1e-18;
            for(int j=st;j<end;j++){
                int k=group(j);
                if(i==j||((k==a)&&(!rank)))continue;
                double change=0.;
                if(rank){
                    auto l=rank+i*n,r=rank+j*n;
                    change=double(l[perm[j]])+r[perm[i]]-l[perm[i]]-r[perm[j]];
                }
                swap(perm[i],perm[j]);
                if(a>=0)change+=one(a)-cur[a];
                if(k>=0&&k!=a)change+=one(k)-cur[k];
                swap(perm[i],perm[j]);
                if(change<best){best=change;take=j;}
            }
            if(take>=0){
                swap(perm[i],perm[take]);int k=group(take);
                if(a>=0)cur[a]=one(a);
                if(k>=0)cur[k]=one(k);
                changes++;
            }
        }
        if(!changes)break;
    }
    return accumulate(cur.begin(),cur.end(),0.);
}

// pair96.cpp from #144, adapted for Linux by #151
// SPDX-License-Identifier: Apache-2.0
// Exact paired-row prices. Eliminate the two six-bit endpoints for each lane first.
// With one prescribed syndrome, enumerate two lanes against three with an admissible bound.
#include <cstdint>
#include <algorithm>
#include <vector>
#include <numeric>
using namespace std;
extern "C" int ten(int n,int k,const uint8_t* q,const double *g,const double *h,
    const uint16_t *tab,double *price,const uint16_t* goals,uint8_t* out,int radius,double floor){
    if(k<1||k>14)return -1;
    int S=1<<k;
    vector<double> cur(S),nxt(S);
    vector<int> tail(S);
    for(int r=0;r<n;r++){
        double c[5][64],x[2][64];int ax[5][64];int joint[5][64];
        for(int j=0;j<5;j++){
            for(int t=0;t<2;t++){
                int id=10*r+5*t+j;
                int a=((q[id]&63)^32)-32;
                for(int b=0;b<64;b++){
                    int d=((b^32)-32)-a;
                    double val=h[id]*d*d;
                    x[t][b]=abs(d)>radius?1.e100:(floor>=0?max(val+d*g[id],floor*val):val+d*g[id]);
                }
            }
            for(int z=0;z<64;z++){
                double v=1.e100;int pick=0;
                for(int u=0;u<64;u++){
                    double a=x[0][u]+x[1][u^z];
                    if(a<v){v=a;pick=u;}
                }
                c[j][z]=v;ax[j][z]=pick;joint[j][z]=tab[64*j+z];
            }
        }
        fill(cur.begin(),cur.end(),1.e100);
        for(int a=0;a<64;a++)for(int b=0;b<64;b++){
            int u=joint[0][a]^joint[1][b];
            double d=c[0][a]+c[1][b];
            if(d<cur[u]){cur[u]=d;tail[u]=a|(b<<6);}
        }
        if(!goals){
            for(int j=2;j<5;j++){
                fill(nxt.begin(),nxt.end(),1.e100);
                for(int u=0;u<64;u++){
                    double cost=c[j][u];int bits=joint[j][u];
                    for(int t=0;t<S;t++)nxt[t]=min(nxt[t],cur[t^bits]+cost);
                }
                cur.swap(nxt);
            }
            copy(cur.begin(),cur.end(),price+size_t(r)*S);
        }else{
            int g0=goals[r],z=0;
            int order[5][64];
            for(int j=2;j<5;j++){
                iota(order[j],order[j]+64,0);
                sort(order[j],order[j]+64,[&](int a,int b){return c[j][a]<c[j][b];});
            }
            double minab=*min_element(cur.begin(),cur.end());
            double best=1.e99;
            for(int i:order[2]){
                double d=c[2][i];
                if(d+c[3][order[3][0]]+c[4][order[4][0]]+minab>=best)break;
                for(int j:order[3]){
                    double w=d+c[3][j];
                    if(w+c[4][order[4][0]]+minab>=best)break;
                    int t=g0^joint[2][i]^joint[3][j];
                    for(int l:order[4]){
                        double v=w+c[4][l];
                        if(v+minab>=best)break;
                        int index=t^joint[4][l];
                        if(v+cur[index]<best){
                            best=v+cur[index];z=tail[index]|(i<<12)|(j<<18)|(l<<24);
                        }
                    }
                }
            }
            if(best>=1.e90)return r+1;
            price[r]=best;
            for(int j=0;j<5;j++){
                int u=(z>>(6*j))&63;
                int b=ax[j][u];
                out[10*r+j]=(b^((b&32)<<1));
                b^=u;
                out[10*r+5+j]=(b^((b&32)<<1));
            }
        }
    }
    return 0;
}

'''

def engine_root(given):
    if given:
        return Path(given).resolve()
    for root in (ENGINE,HERE,HERE.parent/'chem_v9_113_brot6_jointgroup_and_colab'/'colab_v9_sub200m'):
        if (root/'coupled.py').is_file() and (root/'dfthcsos'/'scoreinfra').is_dir():
            return root
    raise FileNotFoundError("Cannot locate the #113 engine used by jobs 04db/04e. Pass --engine.")

def imports(root, official=None):
    global dm, ref, cp, co, decode, chart_gradient, matched, pack, proj, unpack, fixed, S, beta
    sys.path.insert(0,str(root))
    if official:
        sys.path.insert(0,str(official))
    from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref, costs_prepare as cp
    import coupled as co
    decode, chart_gradient, matched = co.decode, co.chart_gradient, co.matched
    pack, proj, unpack = co.pack, co.proj, co.unpack
    fixed = ref.load_fixed_shifts()
    S = dm.symmetric_from_lower(fixed["Hsym_lower"],76).astype(float)
    beta = float(fixed["H1_I"].item())-.5*np.trace(S)

def integer_rank(seq):
    basis = {}
    for value in seq:
        v = int(value)
        while v:
            lead = v.bit_length()
            if lead not in basis:
                basis[lead] = v
                break
            v ^= basis[lead]
    return len(basis)

def offsets(n):
    h = np.arange((n+15)//16)
    car = np.stack([((h>>a)&(h>>b)&1) for a,b in
                    [(0,1),(2,3),(4,5),(0,4),(1,3)]],axis=1).astype('u1')
    return (car[np.arange(n)//16][:,np.arange(75)%5]<<6)

def gauge(q,e):
    off = offsets(len(q))
    after,_,sign = frame(q,e,off)
    a = dm.reconstruct_u_vectors(q.astype(float)/64,e)
    b = dm.reconstruct_u_vectors(after.astype(float)/64,e)
    err = float(np.max(np.abs(b-sign[:,None]*a)))
    require(err<1e-14 and np.array_equal(((after>>6)^(after>>5))&1,off>>6),f"gauge error {err}")
    return after,err

def load_state(path):
    with np.load(path,allow_pickle=False) as z:
        require(int(z["brot"].item())==7,"expected seven-bit input")
        w = z["W"].astype(float)
        q,e,hi = z["angle_words"],z["tree_edges"],z["H2_I"].astype(float)
        r,b,c = w.shape
        require(min(w.shape)>0 and hi.shape==(r,c) and np.isfinite(w).all() and np.isfinite(hi).all(),"weights")
        require(q.shape==(76+r*b,75) and q.dtype.kind in "ui" and q.max()<128 and q.min()>=0,"words")
        require(e.shape==(75,2) and e.dtype.kind in "ui" and e.min()>=0 and e.max()<76,"edges")
        for k in fixed:
            require(np.array_equal(z[k],fixed[k]),"wrong fixed shift "+k)
        return q.astype('u1'),e.astype('i8'),w,hi

def payload(q,e,w,hi):
    return dict(angle_words=q,tree_edges=e,W=w,H2_I=hi,U=decode(q[76:],e).reshape(*w.shape[:2],76),
                brot=np.int64(7),**fixed)

# Adapted from #150 stiff.py and trees.py, Apache-2.0. Compute just trace_e2.
def trace_e2(q,e,w,raw):
    """Unnormalized sum over independent per-row angle curvatures (Ha^2/rad^2).
    The shifted physical ERI is used here, never the gap-tilted training target.
    If F=vec_sym(uu^T), X=W^T F and E=X^T X-M, each row contributes
    4 (||w X||^2 ||F'||^2 + <w X,F'>^2 + <w X E,F''> + ||w||^2 F' E F'^T).
    """
    r,b,c=w.shape
    q=q[76:]
    u=decode(q,e)
    i,j,mul=co.I,co.J,co.SC
    D=len(i)
    X=co.tensor(u.reshape(r,b,76),w)
    E=X.T@X
    diag=(i==j).astype(float)
    shift=S[i,j]
    for lo in range(0,D,96):
        a=slice(lo,lo+96)
        z=raw['tei'][i[a,None],j[a,None],i,j].astype(float)
        z+=.5*(diag[a,None]*shift+shift[a,None]*diag)
        E[a]-=z*mul[a,None]*mul
    XE=X@E
    def dot(A,B):return np.einsum('ij,ij->i',A,B)
    gram=(X.reshape(r,c,D)@X.reshape(r,c,D).swapaxes(1,2))
    nz=np.einsum('rbc,rbc->rb',w@gram,w)
    sq=np.einsum('rbc,rbc->rb',w,w)
    out=[]
    for k in range(75):
        live=set(e[k])
        for a,b1 in e[k+1:]:
            if a in live:live.add(b1)
        cols=sorted(live)
        v=u.copy()
        for t in range(74,k,-1):
            a,b1=e[t]
            if b1 not in live:continue
            co1,si=np.cos(q[:,t]*STEP),np.sin(q[:,t]*STEP)
            v[:,a],v[:,b1]=v[:,a]*co1+v[:,b1]*si,v[:,b1]*co1-v[:,a]*si
        du=np.zeros_like(u)
        a,b1=e[k]
        du[:,a],du[:,b1]=-v[:,b1],v[:,a]
        for t in range(k+1,75):
            a,b1=e[t]
            if b1 not in live:continue
            co1,si=np.cos(q[:,t]*STEP),np.sin(q[:,t]*STEP)
            du[:,a],du[:,b1]=du[:,a]*co1-du[:,b1]*si,du[:,a]*si+du[:,b1]*co1
        ddu=np.zeros_like(u)
        ddu[:,cols]=-u[:,cols]
        require(abs(dot(du,u)).max()<1e-14,'rotation tangency')
        ids=np.flatnonzero(np.isin(i,cols)|np.isin(j,cols))
        ii,jj=i[ids],j[ids]
        restricted=E if len(ids)==D else E[np.ix_(ids,ids)]
        total=0.
        for t,W in enumerate(w):
            a=slice(b*t,b*(t+1))
            p=slice(c*t,c*(t+1))
            z,d,g=u[a],du[a],ddu[a]
            fp=(d[:,ii]*z[:,jj]+d[:,jj]*z[:,ii])*mul[ids]
            gp=(g[:,ii]*z[:,jj]+g[:,jj]*z[:,ii]+2*d[:,ii]*d[:,jj])*mul[ids]
            v=nz[t]*dot(fp,fp)+dot(W@X[p][:,ids],fp)**2+dot(W@XE[p][:,ids],gp)
            total+=float((v+sq[t]*dot(fp@restricted,fp)).sum())
        out.append(4*total)
        del restricted
    require(np.isfinite(out).all(),'nonfinite curvature')
    return np.array(out)

def stiff_order(tree,s):
    # Each non-root split depends on the most recent event on its parent.
    # A size-25 down-set can be optimized by subtree knapsack convolution.
    prev={0:-1}
    deps={j:[] for j in range(-1,75)}
    par=[]
    for j,(p,ch) in enumerate(tree):
        require(p in prev and ch not in prev,'invalid split tree')
        d=prev[p]
        deps[d].append(j)
        par.append(d)
        prev[p]=prev[ch]=j
    def dp(j):
        tab={1:(float(s[j]),[j])}
        for child in deps[j]:
            nxt={}
            subtree=dp(child)
            for a,(x,ix) in tab.items():
                for b,(y,iy) in subtree.items():
                    if a+b<=25 and (a+b not in nxt or x+y>nxt[a+b][0]):
                        nxt[a+b]=(x+y,ix+iy)
            tab=nxt
        tab[0]=(0.,[])
        return tab
    pick=set(dp(0)[25][1])
    order=[]
    todo=set(range(75))
    while todo:
        k=max((j for j in todo if par[j] not in todo),key=lambda j:(j in pick,s[j],-j))
        order.append(k)
        todo.remove(k)
    require(set(order[:25])==pick,'non-ideal selection')
    return order

def commute(state,order):
    q,e,w,hi=state
    require(sorted(order)==list(range(75)),'edge permutation')
    z,t=q[:,order],e[order]
    # Check before regauging. Regauging separately permits one whole-vector sign.
    x=dm.reconstruct_u_vectors(q.astype(float)/64,e)
    y=dm.reconstruct_u_vectors(z.astype(float)/64,t)
    diff=float(abs(y-x).max())
    require(x.tobytes()==y.tobytes() and diff<1e-14,'noncommuting order')
    return (z,t,w,hi),diff

def stiffpack(state,raw):
    q,e,w,hi=state
    s=trace_e2(q,e,w,raw)
    order=stiff_order(e,s)
    packed,diff=commute(state,order)
    old=float(s[25:].sum())
    new=float(s[order[25:]].sum())
    use=new<old
    return dict(order_new_to_old=order,selected='packed' if use else 'original',
                trace_e2=s.tolist(),original_tail=old,packed_tail=new,
                reduction_pct=100*(old-new)/old if old>0 else None,
                max_diff=diff,bit_identical=True)

def apply_packing(state,info):
    candidate,diff=commute(state,info['order_new_to_old'])
    require(diff==info['max_diff'] and info['bit_identical'],'stiffpack replay')
    return candidate if info['selected']=='packed' else state



# #150 mixed.py plane objective, generalized to overlapping adjacent leaders.
def offset_fit(cost):
    """Minimize each binary plane over all low patterns modulo complementation.
    Given a low pattern, the best high bit is independent for every bank.
    Alternate conditional solves when a lane shares two planes.
    """
    n=len(cost)
    ids=np.arange(n)
    s=np.zeros(n,dtype='u1')
    for bit in ([0] if cost.shape[1]==2 else [1,0,1,0]):
        v=s & np.uint8(255^(1<<bit))
        diff=np.zeros(((n+15)//16)*16)
        diff[:n]=cost[ids,v|(1<<bit)]-cost[ids,v]
        diff=diff.reshape(-1,16)
        best=-1.
        for i in range(0,32768,2048):
            pattern=1.-2.*((np.arange(i,i+2048)[:,None]>>np.arange(16))&1)
            scores=pattern@diff.T
            obj=abs(scores).sum(1)
            k=int(obj.argmax())
            if obj[k]>best:
                best=obj[k]
                out=((pattern[k]<0)^(scores[k,:,None]<0)).astype('u1').ravel()[:n]
        s=v|(out<<bit)
    return s

def has_soft(spec):
    return any('soft_m' in ch for ch in spec)

def soft_install(q,spec,g,h,base,prior=None):
    """Choose six/eight bank-XOR-row planes per boundary, then solve the
    four-state path DP for each row and lane. Common shifts within an island
    preserve all internal follower differences. With prior, retain its tags.
    """
    n=len(q)
    ids=np.arange(n)
    require([ch['start'] for ch in spec]==[3,6,9,11,13],'soft chain')
    z=q.copy()
    V=np.arange(4,dtype='u1')
    opts=[]
    for lane in range(5):
        prices=[]
        for ch in spec:
            cols=np.arange(zone(ch).start+lane,zone(ch).stop,5)
            shift=np.arange(64,dtype='u1')
            delta=signed(q[:,cols,None]^shift)-signed(base[:,cols,None])
            cost=(delta*(g[:,cols,None]+h[:,cols,None]*delta)).sum(1).reshape(n,16,4)
            prices.append((cols,cost.min(1),4*cost.argmin(1)+V))
        opts.append(prices)
    goals=[]
    for j,ch in enumerate(spec[1:],1):
        col=5*ch['start']
        d=q[:,col-5:col]^q[:,col:col+5]
        if prior is not None:
            mask=(1<<np.array(ch['planes']))-1
            targets=prior[:,col-5:col]^prior[:,col:col+5]
        else:
            targets=np.zeros_like(d)
            table={}
            for lane,prices in enumerate(opts):
                c0,c1=prices[j-1][1],prices[j][1]
                for bits in (1,2):
                    size=1<<bits
                    left=c0.reshape(n,-1,size).min(1)
                    right=c1.reshape(n,-1,size).min(1)
                    ix=(d[:,lane,None]^np.arange(size))&(size-1)
                    losses=np.stack([(left+right[ids[:,None],ix^v]).min(1) for v in range(size)],1)
                    ofs=offset_fit(losses)
                    table[lane,bits]=(float(losses[ids,ofs].sum()),ofs)
            pattern=min((pat for pat in itertools.product((1,2),repeat=5) if sum(pat)==30-ch['soft_m']),
                        key=lambda pat:sum(table[lane,bits][0] for lane,bits in enumerate(pat)))
            ch['planes']=list(pattern)
            mask=(1<<np.array(pattern))-1
            for lane,bits in enumerate(pattern):targets[:,lane]=table[lane,bits][1]
        goals.append(((d^targets)&mask).astype('u1'))
    for lane,prices in enumerate(opts):
        cost=prices[0][1]
        back=[]
        for j,ch in enumerate(spec[1:]):
            mask=(1<<ch['planes'][lane])-1
            valid=((V[:,None]^V)&mask)==goals[j][:,lane,None,None]
            bill=np.where(valid,cost[:,:,None],np.inf)
            back.append(bill.argmin(1))
            cost=prices[j+1][1]+bill.min(1)
        v=cost.argmin(1)
        for j in reversed(range(len(spec))):
            cols,_,choice=prices[j]
            z[:,cols]=physical(q[:,cols]^choice[ids,v,None].astype('u1'),q[:,cols])
            if j:v=back[j-1][ids,v]
    return z

def soft_audit(q,ch):
    col=5*ch['start']
    planes=ch['planes']
    require(len(planes)==5 and set(planes)<={1,2} and sum(planes)==30-ch['soft_m'],'shared plane count')
    d=(q[:,col-5:col]^q[:,col:col+5])&63
    a=np.arange(len(q))
    mix=d^d[a//16*16]^d[a%16]^d[0]
    require(not (mix&((1<<np.array(planes))-1)).any(),'bank XOR row plane')
    rank=integer_rank(pack5(mix))
    require(rank<=ch['soft_m'],'soft rank')
    return dict(m=rank,limit=ch['soft_m'],L=15,planes=planes,rule='bank XOR row')



def arm_specs():
    # A follower index denotes its right endpoint. Connected runs share one free anchor.
    def make(regular, omega, m=20, L=15):
        out=[]
        for k in regular:
            if out and out[-1]['stop']==k:
                out[-1]['stop']+=1
            else:
                out.append(dict(start=k-1,stop=k+1,mode=m,L=L))
        out.extend(dict(start=k-1,stop=k+1,mode="omega",L=12) for k in omega)
        used=[i for a in out for i in range(a['start'],a['stop'])]
        require(len(set(used))==len(used) and min(used)>=0 and max(used)<15 and
                max(z['stop']-z['start'] for z in out)<=5,'overlapping islands')
        return out
    a,b,c = [4,5,7,8],[10,12,14],[8,10,12,14]
    def soft(m):
        groups=make(a,b)
        for ch in groups[1:]:ch['soft_m']=m
        return groups

    return {"H0_3L12":make([],b), "H1":make(a,b),
            "H1_L14":make(a,b,L=14), "H1_L13":make(a,b,L=13),
            "H2B3":make([3]+a,b), "H4full":make([2,3,5,6],c),
            "H1_softlead_m24":soft(24), "H1_softlead_m22":soft(22),
            "H4full_L13":make([2,3,5,6],c,L=13),
            "H5_m18":make([2,3,5,6],c,m=18),
            "H4soft":make([3,4,5,6],c),
            "H9soft":make([2,3,4,5,7,8],b),
            "H10soft":make([2,3,4,5,7,8,9,10],[12,14]),
            "H6_5xL12":make([1,2,3,4],[6,8,10,12,14]),
            # V10-TITAN job_04de9d <240M Free-Leader + Deep StageLM Absorption specs:
            "K0_H1":make([4,5,7,8],[10,12,14],m=20,L=15),
            "K1_H4soft":make([3,4,5,6],[8,10,12,14],m=20,L=15),
            "K2_H4soft_L13":make([3,4,5,6],[8,10,12,14],m=20,L=13),
            "K3_3free_8L13m18_1L12":make([4,5,6,7,9,10,11,12],[14],m=18,L=13),
            "K4_4free_8L13m18":make([5,6,7,8,11,12,13,14],[],m=18,L=13),
            "K5_2free_4L13m18_4L12":make([3,4,5,6],[8,10,12,14],m=18,L=13),
            "K6_3free_4L13m18_3L12":make([4,5,6,7],[10,12,14],m=18,L=13),
            "K7_2free_10L13m18":make([3,4,5,6,8,9,10,11,13,14],[],m=18,L=13)}

def estimate(shape,eff,spec):
    r,b,c=shape
    g=cp.SpinFreeData_V1(N=76,R=r,B=b,C=c,chi=10,beta=7)
    a=76+r*b
    prep=[g.outer_state_prep_qubit_cost(),g.inner_state_prep_qubit_cost()]
    Q=35+sum(int(x['persistent']) for x in prep)+max(128-35-(a-1).bit_length(),*(int(x['temporary']) for x in prep))
    T=int(g.outer_state_prep()+g.inner_state_prep()+g.givens_rotations())
    near=min(UNITS,key=lambda k:(abs(k-a),-k))
    u=UNITS[near]
    # Extrapolate only outside measured A. Scale dense/transition costs by H16.
    ratio=((a+15)//16)/((near+15)//16) if a!=near else 1.
    ccx=u['B0']+14*u['B1_dense']
    approx=[]
    if a!=near: approx.append('H16-scaled from A='+str(near))
    links=0
    for ch in spec:
        m,L=ch['mode'],ch['L']
        if m=='omega':m=16
        if m==18:
            cost=.5*(u[f'L{L}_m16']+u[f'L{L}_m20'])
            if f'interpolated L{L}_m18' not in approx:approx.append(f'interpolated L{L}_m18')
        else:cost=u[f'L{L}_m{m}']
        num=ch['stop']-ch['start']-1
        links+=num
        ccx+=num*(cost-u['B1_dense'])
    ccx*=ratio
    soft_units=[]
    for ch in spec:
        if 'soft_m' not in ch:continue
        key='L15_m'+str(ch['soft_m'])
        ref_a=min((x for x in UNITS if key in UNITS[x]),key=lambda k:(abs(k-a),-k))
        value=UNITS[ref_a][key]*((a+15)//16)/((ref_a+15)//16)
        ccx+=value-u['B1_dense']*ratio
        note=key+' H16-scaled from A='+str(ref_a)
        if ref_a!=a and note not in approx:approx.append(note)
        soft_units.append(dict(leader=ch['start'],m=ch['soft_m'],table_A=ref_a,unit=value))
    return dict(A=a,H16=(a+15)//16,Q=Q,T_nl=T,followers=links,unit_table_A=near,
                soft_units=soft_units,projected_ccx=ccx,projected_score=eff*Q*(T+2*ccx),estimates=approx,certified=False)

def null(A):
    """Row basis for the right kernel over GF(2)."""
    a=np.asarray(A,dtype='u1').copy()&1
    piv=[]
    for j in range(a.shape[1]):
        k=len(piv); candidates=np.flatnonzero(a[k:,j])
        if not len(candidates):continue
        i=k+candidates[0];a[[i,k]]=a[[k,i]]
        rows=a[:,j].astype(bool);rows[k]=False
        a[rows]^=a[k];piv.append(j)
    free=np.setdiff1d(np.arange(a.shape[1]),piv)
    v=np.eye(a.shape[1],dtype='u1')[free]
    if piv:v[:,piv]=a[:len(piv),free].T
    return v

def output_basis(m,seed=82):
    """Dense parity checks across words. For k=6, each lane is invertible."""
    if not 14<=m<=30:raise ValueError('m must lie in 14..30')
    rng=np.random.default_rng(seed)
    k=30-m
    while True:
        H=rng.integers(0,2,(k,30),dtype='u1')
        if k>=6:
            for j in range(5):
                x=H[:,j*6:j*6+6]
                while len(null(x)):x[:]=rng.integers(0,2,x.shape,dtype='u1')
        P=null(H)
        if len(P)==m:return P

def signed(q):return ((np.asarray(q,dtype=int)+32)%64)-32

def pack5(x):
    return ((np.asarray(x,'u4')&63)@(1<<np.arange(0,30,6,dtype='u4'))).astype('u4')

def unpack5(d):
    return ((np.asarray(d,'u4')[...,None]>>np.arange(0,30,6,dtype='u4'))&63).astype('u1')

def physical(x,prev):
    x=np.asarray(x,'u1')&63;prev=np.asarray(prev,'u1')
    g=(prev>>6)^((prev>>5)&1)
    return x|(((x>>5)^g)<<6)

def frame(q,tree,offset):
    """The inverse is the same recurrence with the desired input frame.
    Direction signs are the local chart Jacobian for a fixed discrete word.
    """
    s=np.zeros((len(q),76),np.uint8)
    d=np.empty(q.shape,np.int8)
    out=np.empty(q.shape,np.uint8)
    f=np.broadcast_to(offset,q.shape)
    for k in range(74,-1,-1):
        p,c=tree[k]
        d[:,k]=1-2*(s[:,p]^s[:,c]).astype('i1')
        t=(q[:,k].astype('i2')*d[:,k])&127
        toggle=((t>>6)^((t>>5)&1)^(f[:,k]>>6)).astype('u1')
        out[:,k]=t^(toggle<<6)
        s[:,p]^=toggle
    return out,d,1-2*s[:,0].astype('i1')

def lookup(P):
    return np.bitwise_xor.reduce((((np.arange(64)[:,None]>>np.arange(6))&1)[None,:,:]*P[:,None,:]).astype('u2'),axis=2)

def parity(q,P):
    return np.bitwise_xor.reduce(lookup(P)[np.arange(q.shape[1]),q&63],axis=1)

def basis(seed,k):
    rng=np.random.default_rng(seed)
    P=[]
    for i in range(5):
        row=[]
        if k==6:
            # Distinct cheapest one-step syndromes and independent columns.
            row=[1<<i]
        while len(row)<6:
            trial=int(rng.integers(1,1<<k))
            if integer_rank(row+[trial])>len(row):row.append(trial)
        P.append(row)
    if integer_rank(sum(P,[]))!=k:return basis(seed+77,k)
    return np.array(P,'u2')

def bestblock(q,trial,gain,groups,limit=350):
    block=gain.argmax(1);value=gain.max(1);loc=np.flatnonzero(value>1e-18)
    loc=loc[np.argsort(-value[loc])[:limit]]
    alt=q[loc].copy()
    for j in np.unique(block[loc]):
        sel=np.flatnonzero(block[loc]==j); idx=groups[j]
        alt[sel[:,None],idx]=trial[loc[sel,None],idx]
    return loc,alt

def prices1(q,H,edges):
    rows=decode(q,edges);err,_,_,vals,_=matched(H,rows)
    g,amp=chart_gradient(q,edges,vals[:,None]*(rows@err))
    return g/STEP,.5*(amp*vals[:,None])**2

def joint_blocks(q,alt,w,tree,loc,block,u,y,res,grad_one=None):
    """For each group t, Delta_t = B_t^T D_t + D_t^T B_t with B_t=A_t+K_tt D_t/2."""
    if not len(loc):return q.copy(),0,0.
    block,perm=np.unique(block,return_inverse=True)
    order=np.argsort(perm);loc=loc[order];perm=perm[order]
    start=np.r_[0,np.flatnonzero(np.diff(perm))+1]
    d=proj(decode(alt[loc],tree))-proj(u[loc])
    c=np.zeros((len(loc),len(w),w.shape[2]))
    c[np.arange(len(loc)),loc//w.shape[1]]=w.reshape(-1,w.shape[2])[loc]
    c=c.reshape(len(loc),-1)
    b=c@y
    for i,j in zip(start,np.r_[start[1:],len(loc)]):
        b[i:j]+=.5*(c[i:j]@c[i:j].T)@d[i:j]
    lin=4*np.einsum('ij,ij->i',b,d@res)
    bd=b@d.T
    gram=2*((b@b.T)*(d@d.T)+bd*bd.T)
    if grad_one is not None:
        z,rows,e,U,match,alpha=grad_one
        delta=z[loc,None]*(d-(d@proj(U.T[match]).T)@proj(rows))
        lin+=2*alpha*(delta@pack(e))
        gram+=alpha*(delta@delta.T)
    linear=np.add.reduceat(lin,start)
    G=np.add.reduceat(np.add.reduceat(gram,start,axis=0),start,axis=1)
    gain=linear+G.diagonal()
    active=np.ones(len(start),bool)
    total=0.
    while active.any():
        j=np.where(active,gain,np.inf).argmin()
        if gain[j]>=-1.e-16:break
        total+=gain[j]
        gain+=2*G[j]
        active[j]=False
    after=q.copy();change=loc[~active[perm]];after[change]=alt[change]
    return after,len(change),total

def polish147(w,o,n=160):
    X=np.concatenate([w,(w.sum(1)+o)[:,None]],axis=1)
    orig=X.copy()
    eye=np.eye(w.shape[-1])
    tr=lambda y:y.swapaxes(1,2)
    for eps in [3e-5,4e-6,5e-7,5e-8,5e-9,1e-10]:
        def fg(a,output=False):
            A=a.reshape(len(X),len(eye),len(eye));S=A-tr(A)
            B=np.linalg.inv(eye-S)
            Q=2*B-eye
            Z=X@Q
            if output:return Z
            absz=np.hypot(Z,eps); L=absz.sum(1,keepdims=True)
            grad=tr(B)@(tr(X)@(L*Z/absz))@tr(B)
            return .25*(L**2).sum(),(grad-tr(grad)).ravel()
        sol=minimize(fg,np.zeros(len(X)*eye.size),method='L-BFGS-B',jac=True,options=dict(ftol=5e-16,gtol=1.e-11,maxiter=n,maxcor=14,maxls=40))
        Y=fg(sol.x,True)
        take=(abs(Y).sum(1)**2).sum(1)<(abs(X).sum(1)**2).sum(1)
        X[take]=Y[take]
        
    assert np.abs(X@tr(X)-orig@tr(orig)).max()<1.e-11
    return X[:,:-1],X[:,-1]-X[:,:-1].sum(1)

def soften_order(e,h,initial,spec,cfg):
    mode=cfg['improve']
    # Criterion changes only the search order, never a parity condition.
    weight,omega,local,exponent,seed,steps={
      1:(.075,.23,.09,.74,1009,9700),
      2:(.025,.42,.14,.77,913,10800),
      3:(.11,.15,.08,.66,1103,15000),
      4:(.025,.16,.09,.88,704,14000),
      5:(.06,.08,.06,.71,725,13100),
      6:(.055,.33,.13,.70,2077,12300),
      7:(.050,1.30,.26,.74,965,13600),
      8:(.070,2.50,.58,.69,1449,12700),
      9:(.121,1.78,.41,.81,2512,13900),
      10:(.20,3.8,1.40,.74,990,14400),
    }[mode]
    lib=LIB
    lib.price98.restype=ct.c_double
    lib.price98.argtypes=[ct.c_int]*4+[ct.c_void_p]*3+[ct.c_double]*3+[ct.c_int]
    steps=cfg.get('steps',steps)
    logh=np.ascontiguousarray(np.log2(np.maximum(1.e-19,h)),'f8')
    wt=np.ones(len(h),'f8');wt[:76]=weight
    used={};constraints=[]
    for j,pair in enumerate(e):
        for v in pair:
            if v in used:constraints.append((used[v],j))
            used[v]=j
    before,after=np.asarray(constraints).T
    groups=np.full(75,-1)
    for i,c in enumerate(spec):groups[5*c['start']:5*c['stop']]=i
    perm=np.ascontiguousarray(initial,'i4')
    inverse=perm.argsort()
    def cost(i,stride=3):
        ch=spec[i]
        width=5*(ch['stop']-ch['start']);kind=ch['mode']
        k={'omega':-1,'local':-2}[kind] if type(kind)==str else 30-kind
        return lib.price98(len(h),width,k,ch.get('first_k',k),logh.ctypes.data,perm[5*ch['start']:].ctypes.data,wt.ctypes.data,omega,local,exponent,stride)
    rng=np.random.default_rng(seed+cfg['seed'])
    for stage,(iters,stride,heat) in enumerate([(steps,3,.0075),(steps//3,1,.00023)]):
        prev=np.array([cost(i,stride) for i in range(len(spec))])
        first=now=prev.sum()
        best=(now,perm.copy())
        for temp,(a,b) in zip(np.geomspace(heat,.000001,iters),rng.integers(1,75,(iters,2))):
            if a==b or (groups[a]==groups[b] and (groups[a]==-1 or a%5==b%5)):continue
            i,j=perm[a],perm[b]
            inverse[i],inverse[j]=b,a
            if not np.any(inverse[before]>=inverse[after]):
                perm[a],perm[b]=j,i
                z=prev.copy()
                for g in set([groups[a],groups[b]])-{-1}:z[g]=cost(g,stride)
                total=z.sum()
                if total<now or rng.random()<np.exp((now-total)/max(1.e-25,temp*now)):
                    now=total;prev=z
                    if now<best[0]:best=(now,perm.copy())
                    continue
                perm[a],perm[b]=i,j
            inverse[i],inverse[j]=a,b
        print('soft-layout',stage,mode,first,best[0],best[0]/max(first,1e-100),prev,flush=True)
        perm=best[1];inverse=perm.argsort()
    assert not np.any(inverse[before]>=inverse[after])

    return perm

def raw_check(raw,q,e,w,hi,independent):
    """External unmodified verifier is authoritative. Input hi is the actual serialized H2_I."""
    o=hi-w.sum(1)
    v=dm.evaluate_dfthc_angle_words(q,w,o,S,beta,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    err=[1000*float(v['error_'+str(i)]) for i in [1,2]]
    result=dict(e1_mHa=err[0],e2_mHa=err[1],gap_in_domain=bool(v['gap_in_domain']),
                **{k:float(v[k]) if np.isfinite(v[k]) else None for k in ('E_gap','Lambda','lambda_eff','E_SOS')})
    result["passes"]=bool(v['gap_in_domain'] and v['E_gap']>3.914898 and v['Lambda']>49 and max(err)<=20.)
    if independent:
        # Independent direct raw-Hamiltonian contraction in the verifier's FP64 order.
        U=np.zeros((len(q),76))
        U[:,0]=1.
        for j,(a,b) in enumerate(e):
            x=U[:,a].copy()
            theta=(q[:,j].astype(float)/64)*np.pi
            U[:,a],U[:,b]=x*np.cos(theta),x*np.sin(theta)
        U/=np.linalg.norm(U,axis=1,keepdims=True)
        u=U[76:].reshape(*w.shape[:2],76)
        u=u/np.linalg.norm(u,axis=2,keepdims=True)
        X=np.einsum('tjp,tjq,tjl->tlpq',u,u,w,optimize=True)
        X=np.tril(X)+np.tril(X,-1).swapaxes(-1,-2)
        h=raw['oei']-.5*np.einsum('prrq->pq',raw['tei'])
        z=np.einsum('rc,rcpq->pq',o,X,optimize=True)
        shift=(raw['electrons']*.5)*S
        eye=beta*np.eye(76)
        vals,V=np.linalg.eigh(h-shift+eye-z)
        _,perm=linear_sum_assignment(-abs(U[:76]@V))
        hq=np.einsum('j,jp,jq->pq',vals[perm],U[:76],U[:76],optimize=True)
        e1=1000*float(np.linalg.norm(hq+shift-eye+z-h))
        delta=np.einsum('rcpq,rcst->pqst',X,X,optimize=True)
        delta-=raw['tei']
        ii=np.arange(76)
        delta[:,:,ii,ii]-=S[:,:,None]/2
        delta[ii,ii,:,:]-=S[None]/2
        e2=1000*float(np.linalg.norm(delta.ravel()))
        diffs=[abs(x-y) for x,y in zip(err,(e1,e2))]
        require(max(diffs)<1.e-12,f"raw replay mismatch (mHa) {diffs}")
        result.update(independent_mHa=[e1,e2],abs_delta_mHa=diffs)
    return result

class Math:
    """One raw FCIDUMP load per process. The V9 packed matrix only guides optimization."""
    def __init__(self,root,smoke):
        self.root=root
        self.smoke=smoke
        self.raw=ref.load_reference(ref.check_fcidump())
        self.inputs={k:sha(p) for k,p in dict(FCIDUMP=ref.PACKAGED_FCIDUMP,
            shifts=ref.PACKAGED_FIXED_SHIFTS,math=dm.__file__,parser=ref.__file__,
            costs=cp.__file__,coupled=co.__file__,matrix=root/'M.npy',context=root/'context.npz').items()}
        require(self.inputs['FCIDUMP']=='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd','FCIDUMP hash')

        pins=json_at(root/'inputs.json')
        require(self.inputs['matrix']==pins['packed_sha256'] and self.inputs['context']==pins['context_sha256'],'V9 inputs')
        with np.load(root/'context.npz') as z:
            self.model=SimpleNamespace(M=np.load(root/'M.npy',mmap_mode='r'),base=z['base'],g0=float(z['g0'].item()))
            d=z['d']
            tilt=2*max(float(z['gap'].item())-3.914904,0)/float(d@d)**2
        self.model.target=self.model.M+tilt*np.outer(d,d)
        if GPU is not None:
            self.target=GPU.as_tensor(self.model.target,device='cuda')
    def execute(self,method,arrays,params):
        q,e,w,hi=(arrays[k] for k in ('q','e','w','hi'))
        if method=='stiffpack':return stiffpack((q,e,w,hi),self.raw),{}

        if method=='measure':
            return raw_check(self.raw,q,e,w,hi,self.smoke),{}
        o=hi-w.sum(1)
        raw=self.model
        raw.e=e
        if method=='fit':
            n,alpha,eta,cut=params
            w,o,st=co.fit(raw,q,w,o,n,alpha,eta,cut)
            return st,dict(w=w,hi=o+w.sum(1))
        if method=='fresh':
            from common import density
            y=co.tensor(decode(q[76:],e).reshape(*w.shape[:2],76),w)
            with np.load(self.root/'context.npz') as z:d=z['d']
            initial=density(raw.base,lambda x:(y@x)@y,d,n=300 if self.smoke else 1900)
            o=co.soften(raw,y,-(y@initial).reshape(len(w),-1),.10)
            w,o=co.gap_retract(raw,y,w,o)
            y=co.tensor(decode(q[76:],e).reshape(*w.shape[:2],76),w)
            H=raw.base-unpack(o.ravel()@y)
            grid=co.one_grid(H,e,share=.068 if self.smoke else .057,inner=30 if self.smoke else 55)
            grid,_,_=co.polish_one(H,grid,e,rounds=4 if self.smoke else 10)
            return {},dict(grid=grid,H=H,w=w,hi=o+w.sum(1))
        if method=='absorb':
            y=co.tensor(decode(q[76:],e).reshape(*w.shape[:2],76),w)
            rows=decode(q[:76],e)
            o=co.absorb_one(raw,y,w,o,rows,cut=.0193)
            o=co.active_offsets(raw,y,w,o,rows,cut=.01950)
            w,o=co.gap_retract(raw,y,w,o)
            w,o=co.rotate(w,o,40 if self.smoke else 160)
            return {},dict(w=w,hi=o+w.sum(1))

        if method=='refit':
            u=decode(q[76:],e)
            w=co.exact_refit(u,w,raw.target,params[0])
            y=co.tensor(u.reshape(*w.shape[:2],76),w)
            rows=decode(q[:76],e)
            o=co.absorb_one(raw,y,w,o,rows,cut=.0193)
            w,o=co.gap_retract(raw,y,w,o)
            return {},dict(w=w,hi=o+w.sum(1))
        if method=='gradient':
            alpha=params[0]
            r,b,c=w.shape
            u=decode(q[76:],e)
            if GPU is None:
                y=co.tensor(u.reshape(r,b,76),w)
                res=y.T@y-raw.target
                gy=(y@res).reshape(r,c,-1)
                grad=np.empty_like(u)
                mass=np.empty((r,b))
                for i in range(r):
                    sl=slice(b*i,b*i+b)
                    t=w[i]@y[c*i:c*i+c]
                    mass[i]=(t*t).sum(1)
                    grad[sl]=2*(unpack(w[i]@gy[i])@u[sl,:,None])[:,:,0]
            else:
                dev=lambda x:GPU.as_tensor(x,device='cuda')
                ii,jj,s=map(dev,(co.I,co.J,co.SC))
                v=dev(u)
                W=dev(w)
                Y=(W.mT@(v[:,ii]*v[:,jj]*s).reshape(r,b,-1)).reshape(r*c,-1)
                E=Y.T@Y-self.target
                a=(W@(Y@E).reshape(r,c,-1)).reshape(len(u),-1)/s
                G=GPU.empty((len(u),76,76),dtype=GPU.float64,device="cuda")
                G[:,ii,jj]=a
                G[:,jj,ii]=a
                grad=(2*(G@v[:,:,None])[:,:,0]).cpu().numpy()
                mass=(W@Y.reshape(r,c,-1)).square().sum(2).cpu().numpy()
                y,res=Y.cpu().numpy(),E.cpu().numpy()
            g,amp=chart_gradient(q[76:],e,grad)
            h=mass.reshape(-1,1)*amp**2
            H=raw.base-unpack(o.ravel()@y)
            g1,h1=prices1(q[:76],H,e)
            rows=decode(q[:76],e)
            err,ev,V,_,perm=matched(H,rows)
            z=(w@o[:,:,None]).reshape(-1)
            if alpha:
                adj=np.empty_like(ev)
                adj[perm]=proj(rows)@pack(err)
                x=alpha*z[:,None]*(u@(err-(V*adj)@V.T))
                add,_=chart_gradient(q[76:],e,x)
                g+=add
                h+=.5*alpha*(amp*z[:,None])**2
            self.anchor=(u,y,res,(z,rows,err,V,perm,alpha) if alpha else None)
            return dict(e1=1000*float(np.linalg.norm(err)),e2=1000*float(np.linalg.norm(res))),dict(
                g=np.vstack((.45*g1,g/STEP)),h=np.vstack((.45*h1,h)))
        if method=='accept':
            # #98 joint acceptance. Keep all members of each parity check together.
            u,y,res,data=self.anchor
            self.anchor=None
            loc,block,alt=arrays['loc'],arrays['block'],arrays['alt']
            alpha=params[0]
            edited,n,_=joint_blocks(q[76:],alt,w,e,loc,block,u,y,res,data)
            if n:
                y2=co.tensor(decode(edited,e).reshape(*w.shape[:2],76),w)
                def loss(Y,E):
                    val=float(np.vdot(E,E))
                    if alpha:
                        err=matched(raw.base-unpack(o.ravel()@Y),decode(q[:76],e))[0]
                        val+=alpha*float(np.vdot(err,err))
                    return val
                if loss(y2,y2.T@y2-raw.target)<loss(y,res):
                    q=q.copy()
                    q[76:]=edited
                else:n=0
            return dict(attempted=len(loc),accepted=int(n)),dict(q=q)
        raise ValueError(method)

def math_host(args):
    """Windows working-set-limited CPU subprocess for WSL smoke only, no network."""
    require(os.name=='nt' and args.cpu and args.smoke,'Windows CPU smoke helper only')
    service=Math(args.engine,True)
    def reply(**fields):
        require(rss()<240000000 and 'torch' not in sys.modules,"CPU host guard")
        print(json.dumps(dict(**fields,rss=rss()),allow_nan=False),flush=True)
    reply(inputs=service.inputs)
    for line in sys.stdin:
        req=json.loads(line)
        try:
            with np.load(args.math_host/'in.npz',allow_pickle=False) as z:
                m,arr=service.execute(*[req['method'],dict(z),req['params']])
            np.savez(args.math_host/'out.npz',**arr)
            reply(metrics=m)
        except Exception:
            reply(error=traceback.format_exc())

def win(path):
    return subprocess.check_output(['wslpath','-w',str(path)],text=True).strip()

class Backend:
    def __init__(self,args,folder):
        self.proc=None
        self.peak=0
        self.folder=folder
        if args.smoke and os.name=='posix' and 'microsoft' in os.uname().release.lower():
            folder.mkdir(parents=True,exist_ok=True)
            cmd=['python.exe','-B','-u',win(SELF),'--cpu','--smoke','--engine',win(args.engine),
                 '--math-host',win(folder)]
            if args.official:cmd.extend(['--official',win(args.official)])
            self.proc=subprocess.Popen(cmd,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
            self.inputs=self.recv()['inputs']
        else:
            self.service=Math(args.engine,args.smoke)
            self.inputs=self.service.inputs
    def recv(self):
        line=self.proc.stdout.readline()
        if not line:raise RuntimeError('CPU math host stopped')
        msg=json.loads(line)
        self.peak=max(self.peak,msg['rss'])
        if 'error' in msg:raise RuntimeError(msg['error'])
        return msg
    def call(self,method,state,*params,**extra):
        arrays=dict(zip(('q','e','w','hi'),state))
        arrays.update(extra)
        if self.proc is None:return self.service.execute(method,arrays,params)
        np.savez(self.folder/'in.npz',**arrays)
        print(json.dumps(dict(method=method,params=params)),file=self.proc.stdin,flush=True)
        rec=self.recv()
        with np.load(self.folder/'out.npz',allow_pickle=False) as z:return rec['metrics'],dict(z)
    def close(self):
        if self.proc:
            self.proc.stdin.close()
            require(self.proc.wait()==0,"math host exit")
            for name in ('in.npz','out.npz'):(self.folder/name).unlink(missing_ok=True)

def ptr(a):
    if a is None:return None
    require(a.flags.c_contiguous,'native buffer stride')
    return a.ctypes.data

def combos(v):
    x=np.array([0],'u4')
    for s in v:x=np.r_[x,x^np.uint32(s)]
    return np.ascontiguousarray(x,'u4')

@lru_cache(None)
def tables():
    P=output_basis(16,87)
    H=null(P)
    pp=[np.flatnonzero(row & (H.sum(0)==1))[0] for row in H]
    leader=combos(1<<np.array(pp))
    codes=combos(P.astype('u4')@(np.uint32(1)<<np.arange(30,dtype='u4')))
    mask=(H.T@(1<<np.arange(14))).astype('u2').reshape(5,6)
    require(np.array_equal(parity(unpack5(leader),mask),np.arange(16384)),'coset leaders')
    return codes,leader,mask

def five(cost,P,k,words=False):
    arr=np.ascontiguousarray(cost,'f8')
    lut=np.ascontiguousarray(lookup(P),'u2')
    n=len(arr)
    require(arr.shape==(n,5,64) and lut.shape==(5,64) and 1<=k<=14 and lut.max()<1<<k,'five shapes')
    bill=np.empty((n,1<<k))
    dst=np.empty(bill.shape,'u4') if words else None
    LIB.five(n,k,ptr(lut),ptr(arr),ptr(bill),ptr(dst))
    return bill,dst

def conditional(q,g,h):
    n=len(q)
    q=np.ascontiguousarray(q,'u1')
    g=np.ascontiguousarray(g,'f8')
    h=np.ascontiguousarray(h,'f8')
    require(q.shape==g.shape==h.shape==(n,10),'paired shape')
    f=np.empty((n,5,64),'f4')
    root=np.empty(f.shape,'u1')
    LIB.conditional98(n,ptr(q),ptr(g),ptr(h),ptr(f),ptr(root))
    return f,root

def bank98(q,g,h,options=8,shortlist=40,keep=False):
    """Minimize the 14-bit common-syndrome bill, then enforce the three L12 checks.
    Missing tail rows are free existential variables and never enter the exported grid.
    On a refresh reuse each bank's initial syndrome so disjoint updates stay legal.
    """
    codes,leader,P=tables()
    cost,roots=conditional(q,g,h)
    old=pack5(q[:,:5]^q[:,5:])
    out=old.copy()
    for i in range(0,len(q),16):
        n=min(len(q)-i,16)
        f=np.zeros((16,5,64),'f4')
        f[:n]=cost[i:i+n]
        if keep:
            candidates=old[i:i+1]
        else:
            bills=five(f[:n],P,14)[0].sum(0)
            candidates=leader[np.argsort(bills)[:options]]
        ans=np.empty(16,'u4')
        z=LIB.coset93(len(candidates),shortlist,ptr(f),ptr(codes),ptr(candidates),ptr(ans))
        actual=f[np.arange(16)[:,None],np.arange(5),unpack5(ans)].sum(dtype=float)
        require(np.isfinite(z) and np.isclose(z,actual,rtol=4e-6,atol=1e-13),'coset93 traceback')
        out[i:i+n]=ans[:n]
    delta=unpack5(out)
    x=roots[np.arange(len(q))[:,None],np.arange(5),delta]
    return physical(np.column_stack((x,x^delta)),q)

def zone(ch):
    return slice(5*ch['start'],5*ch['stop'])

def checks(L):
    if L==12:return [[0,1,8,9],[2,3,10,11],[4,5,12,13]]
    if L==13:return [list(range(0,16,2)),list(range(1,16,2))]
    if L==14:return [list(range(16))]
    return []

def audit(q,spec):
    n=len(q)
    require(q.dtype==np.uint8 and q.shape==(n,75) and q.max()<128,'grid')
    require(np.array_equal(((q>>6)^(q>>5))&1,offsets(n)>>6),'bad carrier')
    a=np.arange(n)
    out={}
    for ch in spec:
        if 'soft_m' in ch:out[str(ch['start'])]=soft_audit(q,ch)

        omega=ch['mode']=='omega'
        P=tables()[2] if omega else np.array(ch['P'],'u2')
        m=16 if omega else ch['mode']
        L=ch['L']
        for k in range(ch['start']+1,ch['stop']):
            delta=q[:,k*5:k*5+5]^q[:,k*5-5:k*5]
            tag=parity(delta,P)
            expect=tag[a//16*16]
            if not omega:expect=expect^tag[a%16]^tag[0]
            require(np.array_equal(tag,expect),f'syndrome violation on {k}')
            d=pack5(delta)
            mixed=d^d[a%16]^d[a//16*16]^d[0]
            rank=integer_rank(mixed)
            require(rank<=m,f'rank {k} = {rank} > {m}')
            for group in checks(L):
                idx=np.arange(0,n-max(group),16)[:,None]+np.array(group)
                require(not np.bitwise_xor.reduce(d[idx],axis=1).any(),f'L{L} parity failure on {k}')
            out[str(k)]=dict(m=rank,limit=m,L=L)
    return out

def node_cost(q,g,h,floor):
    d=signed(np.arange(64))-signed(q)[...,None]
    base=h[...,None]*d*d
    val=base+g[...,None]*d
    return val if floor<0 else np.maximum(val,floor*base)

def regular_prices(x,g,h,ch):
    k=30-ch['mode']
    P=np.asarray(ch['P'],'u2')
    s=zone(ch)
    if ch['stop']-ch['start']==2:
        out=np.empty((len(x),1,1<<k))
        paired(x[:,s],g[:,s],h[:,s],P,k,None,out,.02)
        return out
    return np.stack([five(node_cost(x[:,j:j+5],g[:,j:j+5],h[:,j:j+5],.02),P,k)[0]
                     for j in range(s.start,s.stop,5)],1)

def paired(q,g,h,P,k,goal,price,floor):
    x=np.ascontiguousarray(q,'u1')
    a=np.ascontiguousarray(g,'f8')
    b=np.ascontiguousarray(h,'f8')
    lut=np.ascontiguousarray(lookup(P),'u2')
    y=np.empty_like(x)
    n=len(q)
    require(x.shape==a.shape==b.shape==(n,10) and lut.shape==(5,64) and lut.max()<1<<k,'ten inputs')
    if goal is not None:
        goal=np.ascontiguousarray(goal,'u2')
        require(goal.shape==(n,) and goal.max()<1<<k,'goals')
    require(price.size==n*(1 if goal is not None else (1<<k)) and price.dtype==np.float64,'ten output')
    rc=LIB.ten(n,k,ptr(x),ptr(a),ptr(b),ptr(lut),ptr(price),ptr(goal),ptr(y),63,floor)
    require(not rc,'paired trellis')
    return y

def regular(q,g,h,ch,T,floor=.02):
    P=np.asarray(ch['P'],'u2')
    k=30-ch['mode']
    if T.shape[1]==1:return paired(q,g,h,P,k,T[:,0],np.empty(len(q)),floor)
    # Eliminate a common anchor across all adjacent followers simultaneously.
    result=q.copy()
    for i in range(0,len(q),64):
        t=T[i:i+64]
        rows=np.arange(len(t))
        cost=np.zeros((len(t),1<<k))
        choices=[]
        for j in range(t.shape[1]):
            s=slice(5*j,5*j+5)
            val=node_cost(q[i:i+64,s],g[i:i+64,s],h[i:i+64,s],floor)
            bill,recover=five(val,P,k,True)
            cost+=bill[rows[:,None],t[:,j,None]^np.arange(1<<k)]
            choices.append(recover)
        anchor=cost.argmin(1)
        for j,recover in enumerate(choices):
            s=slice(5*j,5*j+5)
            result[i:i+64,s]=physical(unpack5(recover[rows,t[:,j]^anchor]),q[i:i+64,s])
    return result

def low_parity(low,L):
    for group in checks(L):
        low[group[-1]]=np.bitwise_xor.reduce(low[group[:-1]],axis=0)
    return low

def retag(prices,T,k,L,rng):
    n,m,S=prices.shape
    require(T.shape==(n,m) and S==1<<k and S<=4096,'tags')
    banks=(n+15)//16
    ar=np.arange(S)
    for j in rng.permutation(m):
        data=np.zeros((banks*16,S))
        if m==1:data[:n]=prices[:,0]
        else:LIB.tag_costs(n,m,S,0,m,int(j),ptr(prices),ptr(T),ptr(data))
        bills=data.reshape(banks,16,S)
        high=T[::16,j].copy()
        low=low_parity(sum(bills[i][:,ar^f] for i,f in enumerate(high)).argmin(1),L)
        high=sum(bills[:,i,ar^v] for i,v in enumerate(low)).argmin(1)
        T[:,j]=(high[:,None]^low[None,:]).ravel()[:n]
    if m>1:T[:]^=T[:,:1].copy()

def repair(q,g,h,ch):
    """L14/L13. Each node's XOR defect relative to the anchor lies in ker(P).
    Split the defect over rows along a kernel basis and also try a whole-row correction.
    A correction changes both incident deltas but never their row syndromes.
    """
    if ch['L']==15:return q
    P=np.array(ch['P'],'u2')
    B=null(((P.ravel()[None,:]>>np.arange(30-ch['mode'])[:,None])&1))
    # null() uses an identity submatrix on the free columns.
    piv=[np.flatnonzero(v & (B.sum(0)==1))[0] for v in B]
    basis_words=unpack5(B.astype('u4')@(1<<np.arange(30,dtype='u4')))
    src=q.copy()
    for group in checks(ch['L']):
        idx=np.arange(0,len(q)-max(group),16)[:,None]+np.array(group)
        if not len(idx):continue
        row=np.arange(len(idx))
        anchor=np.bitwise_xor.reduce(q[idx,:5],axis=1)
        for j in range(5,q.shape[1],5):
            s=slice(j,j+5)
            x=q[idx,s].copy()
            defect=(np.bitwise_xor.reduce(x,axis=1)^anchor)&63
            require(not parity(defect,P).any(),'low-tag parity')
            def cost(z):
                d=signed(z)-signed(src[idx,s])
                return (d*(g[idx,s]+h[idx,s]*d)).sum(2)
            whole=physical(x^defect[:,None],x)
            best=cost(whole).argmin(1)
            once=x.copy()
            once[row,best]=whole[row,best]
            bits=(pack5(defect)[:,None]>>np.array(piv))&1
            for b,vec in enumerate(basis_words):
                trial=physical(x^vec,x)
                pos=(cost(trial)-cost(x)).argmin(1)
                hit=bits[:,b].astype(bool)
                x[row[hit],pos[hit]]=trial[row[hit],pos[hit]]
            take=cost(once).sum(1)<cost(x).sum(1)
            x[take]=once[take]
            q[idx,s]=x
    return q


def refine_pairs(z,base,g,h,ch,sweeps=6):
    """Redistribute expensive L13/L14 repairs between rows in the same check.
    A common kernel-valued shift preserves the two tags and all check XORs.
    Use the five-lane trellis for the exact cheapest such shift for a given pair.
    """
    if ch['L'] not in (13,14):return z
    P=np.asarray(ch['P'],'u2')
    k=30-ch['mode']
    rng=np.random.default_rng(5154)
    dst=z.copy()
    price=node_cost(base,g,h,.02)
    cols=np.arange(z.shape[1])
    shifts=np.arange(64,dtype='u1')
    for group in checks(ch['L']):
        idx=np.arange(0,len(z)-max(group),16)[:,None]+np.array(group)
        if not len(idx):continue
        for it in range(sweeps):
            # Sweep disjoint pairs, then refit a free common anchor per lane.
            pair=idx[:,rng.permutation(len(group))].reshape(-1,2)
            for s0 in range(0,len(cols),5):
                jj=cols[s0:s0+5]
                def prices(rows):
                    x=dst[rows[:,None],jj]&63
                    return price[rows[:,None,None],jj[:,None],x[:,:,None]^shifts]
                cost=prices(pair[:,0])+prices(pair[:,1])
                _,ans=five(cost,P,k,True)
                shift=unpack5(ans[:,0])
                for a in pair.T:
                    x=dst[a[:,None],jj]
                    dst[a[:,None],jj]=physical(x^shift,x)
            rows=idx.ravel()
            for l in range(5):
                jj=cols[l::5]
                x=dst[rows[:,None],jj]
                bill=price[rows[:,None,None],jj[:,None],(x[:,:,None]&63)^shifts].sum(1)
                dst[rows[:,None],jj]=physical(x^bill.argmin(1)[:,None],x)
    return dst



def matching(q,e,g,h,spec,b,seed,smoke):
    """Jointly assign physical rows, preserving the one-body and every rho boundary.
    Reprice regular nodes in the gauge of the destination. Omega prices only
    guide permutation. All final words are solved again in the selected frame.
    """
    n=len(q)
    rng=np.random.default_rng(seed)
    ranges=[(0,76)]+[(s,s+b) for s in range(76,n,b)]
    a=np.arange(n)
    off=offsets(n)
    gauges=off[:,:5]>>6
    omega=[]
    smoke_mat=np.zeros((n,n)) if smoke else None

    regulars=[]
    post=frame(q,e,off)[0]
    for ch in spec:
        s=zone(ch)
        if ch['mode']=='omega':
            f,_=conditional(post[:,s],np.zeros_like(g[:,s]),h[:,s])
            rank=None
            if not smoke:
                rank=np.empty((n,16384),'f4')
                for i in range(0,n,64):rank[i:i+64]=five(f[i:i+64],tables()[2],14)[0]
            omega.append((post[:,s],f,rank))
        else:
            k=30-ch['mode']
            ch['P']=basis(seed+ch['start'],k).tolist()
            width=ch['stop']-ch['start']
            width=1 if width==2 else width
            high=rng.integers(1<<k,size=((n+15)//16,width),dtype='u2')
            low=low_parity(rng.integers(1<<k,size=(16,width),dtype='u2'),ch['L'])
            T=np.ascontiguousarray(high[a//16]^low[a%16])
            groups=[]
            for i,j in ranges:
                colors,codes=np.unique(gauges[i:j],axis=0,return_inverse=True)
                if smoke:
                    # No later retag needs these tables. Bound scratch by a single
                    # gauge at a time, independently of the number of banks.
                    t=T[i:j]
                    ix=np.zeros(j-i,'i4')
                    for l,color in enumerate(colors):
                        z,d,_=frame(q[i:j],e,(color[np.arange(75)%5]<<6))
                        C=np.ascontiguousarray(regular_prices(z,g[i:j]*d,h[i:j],ch),'f4')
                        use=np.flatnonzero(codes.ravel()==l)
                        if width==1:
                            smoke_mat[i+use,i:j]+=C[:,0,t[use,0]].T
                        else:
                            tmp=np.zeros((j-i,j-i))
                            LIB.assign_chains(j-i,width,1<<k,0,width,ptr(C),ptr(ix),ptr(t),ptr(tmp))
                            smoke_mat[i+use,i:j]+=tmp.T[use]
                        del C
                    continue

                pool=np.empty((len(colors),j-i,width,1<<k),'f4')
                cache={}
                for l,color in enumerate(colors):
                    z,d,_=frame(q[i:j],e,(color[np.arange(75)%5]<<6))
                    key=d[:,s].tobytes()
                    if key not in cache:
                        pool[l]=regular_prices(z,g[i:j]*d,h[i:j],ch)
                        cache[key]=l
                    else:pool[l]=pool[cache[key]]
                groups.append((i,j,np.ascontiguousarray(codes.ravel(),'i4'),pool))
            regulars.append((ch,T,groups))
    if omega:
        diff=np.ascontiguousarray(np.concatenate([(p[:,:5]^p[:,5:])&63 for p,_,_ in omega],1),'i4')
        costs=np.ascontiguousarray(np.concatenate([f for _,f,_ in omega],1),'f4')
    else:
        diff=costs=None
    order=np.arange(n,dtype='i4')
    best=None
    for it in range(1 if smoke else 7):
        mat=smoke_mat if smoke else np.zeros((n,n))
        for ch,T,groups in regulars:
            for i,j,ix,C in groups:
                t=T[i:j]
                width=T.shape[1]
                if width==1:
                    mat[i:j,i:j]+=C[ix[:,None],np.arange(j-i)[None,:],0,t[:,0,None]]
                else:
                    z=np.zeros((j-i,j-i))
                    LIB.assign_chains(j-i,width,C.shape[-1],0,width,ptr(C),ptr(ix),ptr(t),ptr(z))
                    mat[i:j,i:j]+=z.T
        for _,_,rank in omega:
            if rank is None:continue
            for i in range(0,n,16):
                end=min(n,i+16)
                k=rank[order[i:end]].sum(0).argmin()
                for left,right in ranges:
                    if left<end and right>i:mat[max(i,left):min(end,right),left:right]+=rank[left:right,k]
        if it==0 or not omega:
            for i,j in ranges:order[i:j]=i+linear_sum_assignment(mat[i:j,i:j])[1]
        if omega:
            rates=np.ascontiguousarray(mat,'f4')
            z=LIB.quad93(n,diff.shape[1],b,3 if smoke else 7,int(rng.integers(1<<28)),
                         ptr(order),ptr(diff),ptr(costs),ptr(rates))
        else:
            z=0.0
        loss=z+mat[a,order].sum()
        if best is None or loss<best[0]:best=loss,order.copy(),[T.copy() for _,T,_ in regulars]
        if it<6 and not smoke:
            for ch,T,groups in regulars:
                picked=np.concatenate([C[ix,order[i:j]-i] for i,j,ix,C in groups])
                retag(np.ascontiguousarray(picked),T,30-ch['mode'],ch['L'],rng)
    _,order,tags=best
    for (ch,_,_),t in zip(regulars,tags):ch['tags']=t.tolist()
    require(all(np.array_equal(np.sort(order[i:j]),np.arange(i,j)) for i,j in ranges),'address permutation')
    return order

def schedule(e,H,n,variant,kind):
    # Reverse topological elimination. Each paired slot prefers the softer
    # split for the even member. Sum of minimum stiffness prices endpoint choice.
    from scipy.optimize import milp, LinearConstraint, Bounds
    left=list(range(75)); rows=[]
    def sinks():
        return [i for i in left if not np.isin(e[i],e[[j for j in left if j>i]]).any()]
    def cost(i,j):
        a,b=H[:,i],H[:,j]
        m=np.minimum(a,b)
        return (m**(1. if variant==0 else .76)).sum()
    key=lambda i:H[:,i].sum()
    while len(rows)<n:
        can=sinks()
        count=min(2,n-len(rows),len(can)//10)
        if count:
            pairs=list(itertools.combinations(can,2))
            x=np.array([cost(i,j) for i,j in pairs])
            mat=np.array([[float(i in pair) for pair in pairs] for i in can])
            model=milp(x/x.mean(),integrality=np.ones(len(x)),bounds=Bounds(0,1),
                constraints=[LinearConstraint(mat,0,1),LinearConstraint(np.ones((1,len(x))),5*count,5*count)],
                options={'presolve':True,'threads':1})
            assert model.success
            chosen=sorted((pairs[i] for i in np.flatnonzero(model.x>.5)),key=lambda t:cost(*t))
            # Distribute hard/soft pair prices across the 5-bit lanes.
            for k in range(count):
                group=chosen[k::count]
                oriented=[tuple(sorted(t,key=key,reverse=True)) for t in group]
                rows.append([*map(list,zip(*oriented))])
            for i,j in chosen:left.remove(i);left.remove(j)
        else:
            even=[];odd=[]
            for _ in range(5):
                i=min(sinks(),key=key);left.remove(i);even.append(i)
            for i in even:
                j=min(sinks(),key=lambda j:cost(i,j));left.remove(j);odd.append(j)
            rows.append([odd[::-1],even[::-1]])
    order=np.array(left+[j for g in rows[::-1] for l in g for j in l])
    inv=order.argsort()
    assert np.array_equal(order[inv],np.arange(75))
    for i,j in itertools.combinations(range(75),2):
        if set(e[i])&set(e[j]):assert inv[i]<inv[j]
    return order

def initial_order(e,h,pairs):
    # Topological extraction from the leaves. On trees with a single available
    # edge, preserve its precedence even when that splits a pair.
    remaining=list(range(75))
    ends=[]
    for _ in range(pairs):
        lanes=[]
        for j in range(10):
            used=set()
            available=[]
            for i in reversed(remaining):
                if not used.intersection(e[i]):available.append(i)
                used.update(e[i])
            if j<5:pick=min(available,key=lambda i:h[:,i].sum())
            else:pick=min(available,key=lambda i:np.sum(np.minimum(h[:,i],h[:,lanes[j-5]])**.76))
            lanes.append(pick)
            remaining.remove(pick)
        ends+=lanes
    return np.array(remaining+ends[::-1])

def project(state,backend,spec,smoke):
    q,e,w,hi=state
    _,gh=backend.call('gradient',state,0.)
    g,h=gh['g'],gh['h']
    seed=966 if len(spec)!=6 else 964
    first=initial_order(e,h,sum(z['mode']=='omega' for z in spec))
    if not smoke:
        count=sum(z['mode']=='omega' for z in spec)
        try:
            first=schedule(e,h,count,1,'hybrid')
        except (ValueError,RuntimeError,AssertionError) as exc:
            say('leaf matching fallback',repr(exc))
        first=soften_order(e,h,first,spec,dict(improve=8,steps=9200,seed=seed+17))

    perm=soften_order(e,h,first,spec,dict(improve=8,steps=1250 if smoke else 12700,seed=seed))

    require(np.max(abs(decode(q[:,perm],e[perm])-decode(q,e)))<1e-14,'edge order')
    q,e,g,h=q[:,perm],e[perm],g[:,perm],h[:,perm]
    order=matching(q,e,g,h,spec,w.shape[1],seed,smoke)
    if smoke:say('matching peak bytes',rss())

    post,d,_=frame(q[order],e,offsets(len(q)))
    pre=post.copy()

    g,h=g[order]*d,h[order]
    w=w.reshape(-1,w.shape[-1])[order[76:]-76].reshape(w.shape)
    for ch in spec:
        s=zone(ch)
        if ch['mode']=='omega':
            post[:,s]=bank98(post[:,s],np.zeros_like(g[:,s]),h[:,s],2 if smoke else 8,20 if smoke else 40)
        else:
            x=regular(post[:,s],g[:,s],h[:,s],ch,np.array(ch['tags'],'u2'))
            x=repair(x,g[:,s],h[:,s],ch)
            post[:,s]=refine_pairs(x,pre[:,s],g[:,s],h[:,s],ch)
    if has_soft(spec):post=soft_install(post,spec,g,h,pre)

    audit(post,spec)
    return (post,e,w,hi),dict(edge_order=perm.tolist(),row_order=order.tolist(),seed=seed)

def proposal(q,g,h,spec,start,margin,conditional_only):
    # Row-local moves on an L<15 chain must preserve its entire transition.
    alt=q.copy()
    groups=[]
    free=np.ones(75,bool)
    base=signed(q)
    for i,ch in enumerate(spec):
        s=zone(ch)
        free[s]=False
        if ch['L']==15 and not conditional_only and not has_soft(spec):
            T=np.asarray(ch['tags'][start:start+len(q)],'u2')
            alt[:,s]=regular(q[:,s],g[:,s],h[:,s]*margin,ch,T,-1)
            groups.append(list(range(s.start,s.stop)))
        else:
            for lane in range(5):
                jj=np.arange(s.start+lane,s.stop,5)
                step=1
                if has_soft(spec):
                    step=1<<max((a['planes'][lane] for a in spec[i:i+2] if 'planes' in a),default=0)
                shift=np.arange(0,64,step,dtype='u1')
                delta=signed(q[:,jj,None]^shift)-base[:,jj,None]
                obj=(delta*(g[:,jj,None]+h[:,jj,None]*delta*margin)).sum(1)
                alt[:,jj]=physical(q[:,jj]^shift[obj.argmin(1)][:,None],q[:,jj])
                groups.append(jj.tolist())
    a=np.flatnonzero(free)
    if len(a):
        step=np.rint(-g[:,a]/np.maximum(2*margin*h[:,a],1.e-23)).clip(-2,2).astype(int)
        alt[:,a]=physical((base[:,a]+step).clip(-32,31),q[:,a])
        groups.extend([[i] for i in a])
    delta=signed(alt)-base
    gain=-delta*(g+h*delta)
    return alt,np.stack([gain[:,j].sum(1) for j in groups],1),groups

def regrow98(state,backend,spec,alpha,rounds,smoke):
    q,e,w,hi=state
    if alpha==0. or alpha==.013:
        _,res=backend.call('refit',state,1 if smoke else 6)
        w,hi=res['w'],res['hi']
    stats=[]
    initial_alpha=alpha
    for j in range(rounds+1):
        alpha=initial_alpha*(.28 if j in (5,8) else 1.)
        state=q,e,w,hi
        m,gh=backend.call('gradient',state,alpha)
        g,h=gh['g'],gh['h']
        if j==0:
            # First mixed bank (rows 64..79) stays fixed. Include the legal tail.
            alt=q[76:].copy()
            for ch in spec:
                if ch['mode']!='omega':continue
                s=zone(ch)
                alt[4:,s]=bank98(q[80:,s],g[80:,s],1.006*h[80:,s],keep=True,shortlist=28)
            if has_soft(spec):
                alt[4:]=soft_install(alt[4:],spec,g[80:],1.006*h[80:],q[80:],q[80:])

            loc=np.flatnonzero(np.any(alt!=q[76:],axis=1))
            ids=np.array([0,0,1,1,2,2,3,4,0,0,1,1,2,2,5,6])
            block=(loc+76)//16*7+ids[(loc+76)%16]
        else:
            trial,gain,cols=proposal(q[76:],g[76:],h[76:],spec,76,1.005,j%3==0)
            loc,changes=bestblock(q[76:],trial,gain,cols,220)
            alt=q[76:].copy()
            alt[loc]=changes
            block=np.arange(len(loc))
        result,arr=backend.call('accept',state,alpha,loc=loc,block=block,alt=alt)
        q=arr['q']
        stats.append(dict(kind='bank98' if not j else 'row',**m,**result))
        if j and not result['accepted']:break
    audit(q,spec)
    return (q,e,w,hi),stats

def improve_one(state,spec,root,rounds):
    q,e,w,hi=state
    q=q.copy()
    from lambda_floor_polish import factors
    y=factors(decode(q[76:],e).reshape(*w.shape[:2],76),w)
    with np.load(root/'context.npz') as z:H=z['base']-unpack((hi-w.sum(1)).ravel()@y)
    v=decode(q[:76],e)
    err=np.linalg.norm(matched(H,v)[0])
    for i in range(rounds):
        g,h=prices1(q[:76],H,e)
        trial,gain,groups=proposal(q[:76],g,h,spec,0,1.005,i%3==2)
        loc,alt=bestblock(q[:76],trial,gain,groups,76)
        shifts=decode(alt,e)
        last=err
        for j,k in enumerate(loc):
            old=v[k].copy()
            v[k]=shifts[j]
            f=np.linalg.norm(matched(H,v)[0])
            if f<err-1e-13:q[k],err=alt[j],f
            else:v[k]=old
        if err>=last-1e-11:break
    # Exact coordinate and two-rotation search on the independent leaders.
    protected=np.zeros(75,bool)
    for ch in spec:protected[zone(ch)]=True
    if not protected.all():
        candidate,_,f=co.polish_one(H,q[:76],e,rounds=4,protected=protected)
        if f<err:q[:76]=candidate
    audit(q,spec)
    return q,e,w,hi


def rematch(state,spec,backend,root,smoke):
    """Regenerate the one-body solution, then fit it to the same legal islands.
    Only the first 64 rows can use new L12 checks. The final twelve share
    a bank with two-body addresses, so their XOR differences stay frozen.
    """
    q,e,w,hi=state
    _,a=backend.call('fresh',state)
    grid=a['grid']
    g,h=prices1(grid,a['H'],e)
    omega=[ch for ch in spec if ch['mode']=='omega']
    reg=[ch for ch in spec if ch['mode']!='omega']
    off=offsets(76)
    post=frame(grid,e,off)[0]
    costs=[]
    order=np.ascontiguousarray(np.argsort(-abs(matched(a['H'],decode(grid,e))[3])),'i4')
    base=np.zeros((76,76))
    for ch in reg:
        T=np.asarray(ch['tags'][:76],'u2')
        width=T.shape[1]
        k=30-ch['mode']
        for left in range(0,76,16):
            right=min(76,left+16)
            x,d,_=frame(grid,e,off[left])
            val=np.ascontiguousarray(regular_prices(x,g*d,h,ch),'f4')
            if width==1:base[left:right]+=val[:,0,T[left:right,0]].T
            else:
                tt=np.repeat(T[left:left+1],76,axis=0)
                tt[left:right]=T[left:right]
                ix=np.zeros(76,'i4')
                z=np.zeros((76,76))
                LIB.assign_chains(76,width,1<<k,0,width,ptr(val),ptr(ix),ptr(tt),ptr(z))
                base[left:right]+=z.T[left:right]
    for ch in omega:
        s=zone(ch)
        f,_=conditional(post[:,s],np.zeros_like(g[:,s]),h[:,s])
        val=np.empty((76,16384),'f4')
        for i in range(0,76,16):val[i:i+16]=five(f[i:i+16],tables()[2],14)[0]
        old=q[64:76,s]
        delta=(old[:,:5]^old[:,5:])&63
        for j in range(5):base[64:]+=f[:,j,delta[:,j]].T
        costs.append((f,val,(post[:,s][:,:5]^post[:,s][:,5:])&63))
    if costs:
        diff=np.ascontiguousarray(np.concatenate([d for _,_,d in costs],1),'i4')
        f=np.ascontiguousarray(np.concatenate([f for f,_,_ in costs],1),'f4')
        best=None
        for i in range(4 if smoke else 7):
            mat=base.copy()
            for _,rank,_ in costs:
                for j in range(0,64,16):
                    k=rank[order[j:j+16]].sum(0).argmin()
                    mat[j:j+16]+=rank[:,k]
            if not i:order[:]=linear_sum_assignment(mat)[1]
            rates=np.ascontiguousarray(mat,'f4')
            loss=LIB.quad93(76,diff.shape[1],w.shape[1],5,966+i,ptr(order),ptr(diff),ptr(f),ptr(rates))
            loss+=mat[np.arange(76),order].sum()
            if best is None or loss<best[0]:best=loss,order.copy()
        order=best[1]
    else:
        order[:]=linear_sum_assignment(base)[1]
    out,d,_=frame(grid[order],e,off)
    initial=out.copy()

    h,g=h[order],g[order]*d
    for ch in reg:
        s=zone(ch)
        x=regular(out[:,s],g[:,s],h[:,s],ch,np.asarray(ch['tags'][:76],'u2'))
        if ch['L']<15:
            x[:64]=repair(x[:64],g[:64,s],h[:64,s],ch)
            x[:64]=refine_pairs(x[:64],initial[:64,s],g[:64,s],h[:64,s],ch)

            x[64:]=q[64:76,s]
        out[:,s]=x
    for ch in omega:
        s=zone(ch)
        out[:64,s]=bank98(out[:64,s],np.zeros_like(g[:64,s]),h[:64,s],6,32)
        old=q[64:76,s]
        delta=(old[:,:5]^old[:,5:])&63
        _,roots=conditional(out[64:,s],np.zeros_like(g[64:,s]),h[64:,s])
        x=roots[np.arange(12)[:,None],np.arange(5),delta]
        out[64:,s]=physical(np.column_stack((x,x^delta)),old)
    q=q.copy()
    if has_soft(spec):out=soft_install(out,spec,g,h,initial,q[:76])

    q[:76]=out
    audit(q,spec)
    state=improve_one((q,e,a['w'],a['hi']),spec,root,7 if smoke else 16)
    _,a=backend.call('absorb',state)
    return state[0],e,a['w'],a['hi']

def lock_free(state,spec,problem,rescue=False,th_init_cont=None):
    """Supercharged V10 Continuous StageLM Leader-Absorption + 120-Stage Gauged v9_lock + Pass-2 Relock.
    NEVER modifies any frozen follower column (bit-identical guarantee via hard assertion).
    """
    from chemistry import covariance
    from lm_engine import cpu, flush, gpu
    from topology import stiffness as topo_stiffness
    from v9_lock import Lock, StageLM
    q,e,w,hi=state
    frozen=np.zeros(75,bool)
    for ch in spec:frozen[zone(ch)]=True
    if frozen.all():return state
    frozen_mask=gpu(frozen,GPU.bool)
    job=Lock(problem,e,decode(q[76:],e).reshape(*w.shape[:2],76),w,beta=2.2e-7)
    mid=gpu(offsets(len(q))[76:].astype(float))
    words=gpu(q[76:].astype(float))
    th_words=(mid+(words-mid+64).remainder(128)-64)*STEP
    th_frozen_ref=th_words[:,frozen_mask].clone()
    if th_init_cont is not None:
        th_init=gpu(th_init_cont).clone()
        th_init[:,frozen_mask]=th_frozen_ref
    else:
        th_init=th_words
    job.x=job.join(th_init,gpu(w))
    job.active[:,frozen_mask]=False
    free=int(job.active.sum())
    nu_frozen=job.nu-free
    residual=GPU.zeros_like(job.guide)

    def clamp_free():
        th,_=job.split(job.x)
        clamped=(th/STEP).maximum(mid-32.0).minimum(mid+31.0)*STEP
        th.copy_(GPU.where(job.active,clamped,th))
        th[:,frozen_mask]=th_frozen_ref

    def exact_prices():
        th,ww=job.split(job.x)
        job.anchor()
        u_f,aux=job.chart.forward(th)
        h_f=topo_stiffness(th,ww,job.chart.ed,u_f,aux[0])*0.5
        a_f=(job.y0@job.e0.float()).view(job.r,job.c,job.y0.shape[1])
        gu=job.p.k('adj',job.u0.float(),(ww.float()@a_f).contiguous(),job.p.sym,GPU.empty_like(job.u0,dtype=GPU.float32))
        g_f=job.chart.backward(gu.double().view(-1,N),aux)
        return g_f,h_f

    def lock_grad_clamped(target):
        th,_=job.split(job.x)
        grad,h=exact_prices()
        v=th/STEP
        lo=v.floor().maximum(mid-32.0).minimum(mid+31.0)
        hi_q=v.ceil().maximum(mid-32.0).minimum(mid+31.0)
        dl,dh=lo*STEP-th,hi_q*STEP-th
        cl,ch=grad*dl+0.5*h*dl.square(),grad*dh+0.5*h*dh.square()
        q_sel=GPU.where(cl<=ch,lo,hi_q)
        conf=GPU.where(hi_q==lo,1.0,(ch-cl).abs()/(0.5*(STEP**2)*h+1e-30))
        priority=(h*(0.025+conf.clamp_max(1.0)).pow(0.67)).masked_fill(~job.active,-1.0)
        more=target-(job.nu-int(job.active.sum()))
        if more<=0:return
        vals,ix=GPU.topk(priority.flatten(),more,sorted=False)
        delta=q_sel*STEP-th
        residual.view(-1)[ix]=((grad*delta).abs()+0.5*h*delta.square()).view(-1)[ix]
        job.active.view(-1)[ix]=False
        th.view(-1)[ix]=(q_sel*STEP).view(-1)[ix]
        th[:,frozen_mask]=th_frozen_ref
        rate=min(0.10,max(0.0005,0.005*(target/job.nu/0.02)**0.74))
        job.guide=0.5*rate*h*(h/(h+vals.min().clamp_min(1e-20)))**3*job.active

    def lm_steps(count,cg=80):
        lm=StageLM(job,cg)
        for _ in range(count):
            lm.step()
        job.x=job.join(lm.th,lm.w)
        clamp_free()

    def bcd_sweeps(sweeps=6):
        th_c,w_c=job.state()
        u_c=cpu(job.chart.forward(job.split(job.x)[0])[0]).reshape(job.r,job.b,N)
        best_w=covariance(u_c,w_c,job.c,job.p.M,sweeps)
        job.x=job.join(gpu(th_c),gpu(best_w))
        clamp_free()

    # Phase 1: Pure continuous StageLM + BCD + L-BFGS leader absorption (guide=0!)
    job.guide.zero_()
    e_start=job.anchor()
    if th_init_cont is not None:
        clamp_free()
        bcd_sweeps(6)
        lm_steps(5, 80)
        job.solve(110)
        clamp_free()
    else:
        bcd_sweeps(6)
        lm_steps(14 if not rescue else 20, 80)
        job.solve(180)
        clamp_free()
        bcd_sweeps(6)
        lm_steps(6, 80)
        job.solve(110)
        clamp_free()
    e_absorbed=job.anchor()
    say('lock_free_lm',f'free={free}/{job.nu}','absorbed',f'{e_start:.4f}->{e_absorbed:.4f} mHa')

    # Phase 2: Front-loaded 120-stage gradient-aware clamped v9_lock on free leaders ONLY
    stages=84 if not rescue else 140
    s_front=int(round(0.60*stages))
    mid_n=min(max(24,int(round(0.22*free))),max(24,free-10))
    counts=np.concatenate([
        np.rint(np.geomspace(max(6,min(12,mid_n)),mid_n,s_front)).astype(int),
        np.rint(np.geomspace(min(free,mid_n+1),free,stages-s_front)).astype(int),
    ])
    for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
    counts[-1]=free
    milestones={stages//5,2*stages//5,3*stages//5,4*stages//5,stages-1}
    for j in range(1,stages+1):
        target=nu_frozen+int(counts[j-1])
        lock_grad_clamped(target)
        job.solve(110 if j<stages else 280)
        clamp_free()
        if j in milestones:
            lm_steps(3,76)
            job.solve(90)
            clamp_free()
    bcd_sweeps(8)
    e_p1=job.anchor()

    # Phase 3: Monotonic Pass-2 relock on top-22% worst free leader angles
    saved_x=job.x.clone()
    f0=e_p1
    score=residual.masked_fill(frozen_mask[None,:],-1.0)
    n_re=max(16,min(free,int(round(0.22*free))))
    ix=GPU.topk(score.flatten(),n_re,sorted=False).indices
    job.active.view(-1)[ix]=True
    job.active[:,frozen_mask]=False
    n_act=int(job.active.sum())
    if n_act>0:
        job.guide.zero_()
        lm_steps(4,76)
        job.solve(150)
        clamp_free()
        st2=28
        c2=np.rint(np.geomspace(max(6,n_act//80),n_act,st2)).astype(int)
        for i in range(1,len(c2)):c2[i]=max(c2[i-1]+1,c2[i])
        c2[-1]=n_act
        for j2 in range(1,st2+1):
            lock_grad_clamped(job.nu-n_act+int(c2[j2-1]))
            job.solve(90 if j2<st2 else 240)
            clamp_free()
        bcd_sweeps(8)
        f1=job.anchor()
        if f1>f0+1e-4:
            job.x.copy_(saved_x)
            job.active.fill_(False)
        say('lock_free_lm_p2',f'{f0:.4f}->{f1:.4f} mHa','keep='+str(f1<=f0+1e-4))

    theta,w=job.state()
    del job; flush()
    out=q.copy()
    out[76:]=(np.rint(theta/STEP)%128).astype('u1')
    out[76:,frozen]=q[76:,frozen]
    require(np.array_equal(out[:,frozen],q[:,frozen]),'changed frozen endpoints')
    audit(out,spec)
    problem.chem.prev=None
    w,o,_=problem.chem.correct(decode(out[76:],e).reshape(*w.shape[:2],76),w)
    return out,e,w,o+w.sum(1)

def parser():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--engine',type=Path)
    cli.add_argument('--backup',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--official',type=Path)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--cpu',action='store_true')
    cli.add_argument('--shapes')
    cli.add_argument('--arms')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--worker',type=Path)
    cli.add_argument('--math-host',type=Path)
    cli.add_argument('--library',type=Path)
    cli.add_argument('--winners',type=Path)
    args,other=cli.parse_known_args()
    if other:say('ignoring extra queue arguments',other)
    args.engine=engine_root(args.engine)
    if args.smoke:
        args.cpu=True
        if not args.official:
            source=HERE.parent.parent/'data'/'official'/'verifiers'
            if (source/'dfthcsos').is_dir():args.official=source
    if args.cpu:os.environ['COUPLED_GPU']='0'
    if args.smoke:os.environ['CUDA_VISIBLE_DEVICES']=''
    if args.worker and not args.cpu:strict_gpu()
    imports(args.engine,args.official)
    return args

def shape_key(shape):
    return '_'.join(map(str,shape))

def choose(rows):
    eligible=[r for r in rows if r['metrics']['passes']]
    if not eligible:
        eligible=[r for r in rows if 20<r['metrics']['e2_mHa']<=21.2]
    if not eligible:return None
    return min(eligible,key=lambda r:(r['metrics']['e2_mHa'],r['metrics']['e1_mHa'],r['sha256']))

def discover(args,backend):
    selected,probes,errors={},{},[]
    shapes=set(args.shapes.split(',')) if args.shapes else None
    if args.smoke:
        sources=[args.winners or HERE.parent/'chem_v10_a100_overnight'/'job04c_winners']
    else:
        roots=list(dict.fromkeys([args.backup,args.engine/'runs']))
        sources=[r/s for r in roots for s in SOURCES]
        if args.winners:sources.insert(0,args.winners)
    seen=set()
    for folder in sources:
        if not folder.is_dir():continue
        for shape_dir in sorted(folder.iterdir()):
            if (not shape_dir.is_dir() or shape_dir.is_symlink() or
                (shapes is not None and shape_dir.name not in shapes)):continue
            if len(shape_dir.name.split('_'))!=3 or not all(i.isdigit() for i in shape_dir.name.split('_')):continue
            cands_p = [shape_dir/fn for fn in ('candidate.npz','base_zc.npz','base_car5.npz','base.npz')]
            exp_dir = shape_dir/'exports'
            if exp_dir.is_dir():
                cands_p.extend(sorted(exp_dir.glob('*_base_*.npz')))
            for path in cands_p:
                if not path.is_file() or path.is_symlink():continue
                try:
                    digest=sha(path)
                    if digest in seen:continue
                    state=load_state(path)
                    shape=state[2].shape
                    require(shape_key(shape)==shape_dir.name,"shape/file mismatch")
                    m,_=backend.call('measure',state)
                    info,_=backend.call('stiffpack',state)
                    packed=apply_packing(state,info)
                    m2,_=backend.call('measure',packed)
                    require(m==m2,'commuting order changed chemistry')
                    info.update(mHa_delta=[m2[f'e{i}_mHa']-m[f'e{i}_mHa'] for i in [1,2]])
                    say('STIFFPACK',shape_dir.name,info['selected'],info['reduction_pct'])
                    require(digest==sha(path),'file changed while reading')
                    seen.add(digest)
                    rec=dict(name=shape_dir.name,path=str(path),sha256=digest,metrics=m,
                             stiffpack=info,origin=folder.name,strict_provenance=folder.name in SOURCES[:3])
                    probes.setdefault(shape_dir.name,[]).append(rec)
                    say('BASE',shape_dir.name,path.name,m)
                except Exception as exc:
                    errors.append(dict(path=str(path),error=repr(exc)))
                    say('REJECT',path,exc)
    for name,rows in probes.items():
        rec=choose(rows)
        if rec is None:continue
        score=estimate(tuple(map(int,name.split('_'))),rec['metrics']['lambda_eff'] or 46.94,arm_specs()['H1'])
        selected[name]=dict(**rec,H1=score,rescue=not rec['metrics']['passes'])
    if args.smoke and shapes is not None:require(set(selected)==shapes,'missing smoke shape')
    tasks=sorted(selected.values(),key=lambda z:(z['rescue'],z['H1']['projected_score'],z['name']))
    require(tasks,'No usable seven-bit candidates or near misses in '+str(sources))
    return dict(tasks=tasks,sources=list(map(str,sources)),probes=probes,rejected=errors,
                price_table_sha256=PRICE_SOURCES,inputs=backend.inputs,script_sha256=sha(SELF))

def key(rec):
    m=rec['metrics']
    if m['passes']:return (0,m['lambda_eff'],m['e2_mHa'])
    return (1,max(0,m['e2_mHa']-20)+1.4*max(0,m['e1_mHa']-20),m['e2_mHa'])

class Ledger:
    """Immutable generation per source + executable + execution mode.
    Publish candidate, then hash-bearing metrics, then completion. A partial write
    is never a checkpoint. Repair either replica from the other on restart.
    """
    def __init__(self,args,task,backend,arm):
        self.backend=backend
        self.arm=arm
        self.name=task['name']
        self.source=task['sha256']
        self.script=sha(SELF)
        self.rows={}
        self.resumed=[]
        self.generation=self.source[:16]+'-'+self.script[:16]+('-smoke' if args.smoke else '-cpu' if args.cpu else '-gpu')
        rel=Path(self.name)/self.generation/arm
        self.local=args.out/rel
        self.remote=args.backup/RUN/rel
    def load(self,label):
        for root,other in ((self.local,self.remote),(self.remote,self.local)):
            fp=root/label/'candidate.npz'
            mp=root/label/'metrics.json'
            if not (fp.is_file() and mp.is_file()):continue
            try:
                rec=json_at(mp)
                if (rec['source_sha256']!=self.source or rec['script_sha256']!=self.script or
                    rec['arm']!=self.arm or rec['stage']!=label or rec['sha256']!=sha(fp)):continue
                state=load_state(fp)
                require(shape_key(state[2].shape)==self.name,'resume shape')
                require(audit(state[0],rec['spec'])==rec['layout'],'resume layout')
            except (ValueError,KeyError,OSError,EOFError):
                continue
            transfer(fp,other/label/fp.name)
            transfer(mp,other/label/mp.name)
            self.rows[label]=rec
            self.resumed.append(label)
            return state,rec['spec']
        return None
    def commit(self,label,state,spec,details):
        q,e,w,hi=state
        layout=audit(q,spec)
        m,_=self.backend.call('measure',state)
        folder=self.local/label
        fp=folder/'candidate.npz'
        mp=folder/'metrics.json'
        atomic(fp,lambda f:np.savez(f,**payload(q,e,w,hi)))
        require(all(np.array_equal(a,b) for a,b in zip(load_state(fp),state)),'local NPZ readback')
        score=estimate(w.shape,m['lambda_eff'],spec) if m['lambda_eff'] is not None else None
        rec=dict(name=self.name,arm=self.arm,stage=label,source_sha256=self.source,script_sha256=self.script,
                 sha256=sha(fp),spec=spec,layout=layout,metrics=m,projection=score,details=details,
                 engine='CPU' if GPU is None else 'A100 strict FP32/FP64',inputs=self.backend.inputs)
        write_json(mp,rec)
        for f in (fp,mp):transfer(f,self.remote/label/f.name)
        self.rows[label]=rec
        say(self.name,self.arm,label,'PASS' if m['passes'] else 'MISS',
            'e1=%.7f e2=%.7f lambda=%s'%(m['e1_mHa'],m['e2_mHa'],m['lambda_eff']))
        return state,spec
    def step(self,label,make):
        prior=self.load(label)
        if prior is not None:return prior
        return self.commit(label,*make())
    def best(self):
        win=min(self.rows.values(),key=key)
        return load_state(self.local/win['stage']/'candidate.npz'),win['spec']
    def finish(self):
        win=min(self.rows.values(),key=key)
        result=dict(arm=self.arm,best=win['stage'],metrics=win['metrics'],projection=win['projection'],
                    layout=win['layout'],sha256=win['sha256'],folder=str(self.remote),
                    stages=list(self.rows),passed=[k for k,v in self.rows.items() if v['metrics']['passes']])
        write_json(self.local/'done.json',result)
        transfer(self.local/'done.json',self.remote/'done.json')
        return dict(**result,resumed=self.resumed)

def fixed_polish(ledger,smoke):
    state,spec=ledger.best()
    def rotation(st,steps):
        q,e,w,hi=st
        X=np.concatenate((w,hi[:,None]),axis=1)
        w,o=polish147(w,hi-w.sum(1),n=steps)
        hi=w.sum(1)+o
        Y=np.concatenate((w,hi[:,None]),axis=1)
        err=float(np.max(abs(X@X.swapaxes(1,2)-Y@Y.swapaxes(1,2))))
        require(err<1e-11,'Cayley Gram')
        return (q,e,w,hi),spec,dict(gram_max_diff=err,words_fixed=True)
    original=state[0].copy()
    state,spec=ledger.step('basis147',lambda:rotation(state,5 if smoke else 160))
    for j,eta in enumerate((5.e-6,) if smoke else (5.e-6,2.e-6,9.e-7,3.e-7,1.e-7)):
        def fit():
            _,arr=ledger.backend.call('fit',state,12 if smoke else 135,12.,eta,.019955)
            return (state[0],state[1],arr['w'],arr['hi']),spec,dict(eta=eta,words_fixed=True)
        state,spec=ledger.step(f'fixed147_{j}',fit)
        require(np.array_equal(state[0],original),'changed words in #147')
        if j in (2,4):ledger.step(f'rotate147_{j}',lambda:rotation(state,100))
    return ledger.best()

def run_arm(args,task,backend,base,problem,arm):
    ledger=Ledger(args,task,backend,arm)
    def start():
        spec=arm_specs()[arm]
        state,meta=project(base,backend,spec,args.smoke)
        return state,spec,meta
    state,spec=ledger.step('projected',start)
    has_free=sum(c['stop']-c['start'] for c in spec)<15
    def regrow(alpha,n):
        st,stats=regrow98(state,backend,spec,alpha,n,args.smoke)
        return st,spec,dict(sweeps=stats)
    state,spec=ledger.step('regrow98',lambda:regrow(0.,3 if args.smoke else 22))
    if problem is not None and has_free and not any(z['metrics']['passes'] for z in ledger.rows.values()):
        ledger.step('lm_absorb_post',lambda:(lock_free(state,spec,problem),spec,{}))
        state,spec=ledger.best()
    state,spec=ledger.step('rematch',lambda:(rematch(state,spec,backend,args.engine,args.smoke),spec,{}))
    def fit(eta,n,cut=.0196):
        _,a=backend.call('fit',state,n,14.,eta,cut)
        return (state[0],state[1],a['w'],a['hi']),spec,dict(eta=eta,iterations=n)
    state,spec=ledger.step('coupled',lambda:fit(4e-7,75 if args.smoke else 280))
    if not args.smoke:
        for i,eta in enumerate((1.2e-6,5e-7,1.5e-7,8.e-7,2.e-7,6.e-8)):
            best_m=min(ledger.rows.values(),key=key)['metrics']
            e1=best_m['e1_mHa']
            alpha=(.11 if e1>21.5 else .045 if e1>19.65 else .016 if e1>18.3 else .004)
            if i>=4:alpha=(.013 if i==4 else .028)
            if any(z['metrics']['passes'] for z in ledger.rows.values()):break
            state,spec=ledger.best()
            state,spec=ledger.step(f'joint_{i}',lambda:regrow(alpha,10))
            if i==1 and problem is not None and has_free and not any(z['metrics']['passes'] for z in ledger.rows.values()) and best_m['e2_mHa']<=23.5:
                ledger.step('lm_absorb_mid',lambda:(lock_free(state,spec,problem),spec,{}))
                state,spec=ledger.best()
            state,spec=ledger.step(f'one_{i}',lambda:(improve_one(state,spec,args.engine,9),spec,{}))
            state,spec=ledger.step(f'fit_{i}',lambda:fit(eta,260,.01987))
            if ledger.rows[f'fit_{i}']['metrics']['passes']:break
            if i>=2 and min(v['metrics']['e2_mHa'] for v in ledger.rows.values())>26.5:break
    if args.smoke or any(z['metrics']['passes'] for z in ledger.rows.values()):
        fixed_polish(ledger,args.smoke)
    return ledger.finish()

def worker(args,task,backend):
    name=task['name']
    source=Path(task['path'])
    require(sha(source)==task['sha256'],'selected base changed')
    q,e,w,hi=load_state(source)  # BUGFIX: skip stiffpack inversion (preserves soft followers B10/B12/B14!)
    require(sha(source)==task['sha256'],'source changed during load')
    q,err=gauge(q,e)
    state=q,e,w,hi
    problem=None
    if not args.cpu:
        from lm_engine import start,Problem
        start()
        require(not GPU.backends.cuda.matmul.allow_tf32 and not GPU.backends.cudnn.allow_tf32,'TF32 reset')
        problem=Problem()
    ledger=Ledger(args,task,backend,'base')
    state,_=ledger.step('gauge',lambda:(state,[],dict(max_diff=err,stiffpack=task['stiffpack'])))
    if task['rescue'] or not ledger.rows['gauge']['metrics']['passes']:
        def refit(s):
            _,a=backend.call('fit',s,180,14.,2.e-7,.01975)
            return (s[0],s[1],a['w'],a['hi']),[],dict(fixed_words=True)
        ledger.step('quick_fit',lambda:refit(state))
        if problem is not None:
            state,_=ledger.step('v9_lock',lambda:(lock_free(state,[],problem,True),[],{}))
            state,_=ledger.step('rescue_one',lambda:(improve_one(state,[],args.engine,14),[],{}))
            ledger.step('rescue_fit',lambda:refit(state))
        fixed_polish(ledger,args.smoke)
    elif args.smoke:
        fixed_polish(ledger,True)
    result=dict(name=name,max_diff=err,stiffpack=task['stiffpack'],base=ledger.finish(),arms={},errors={})
    if not result['base']['passed']:
        result['status']='near_miss_unrecovered'
        return result
    base,_=ledger.best()
    if args.smoke and not task['rescue']:base=(q,e,w,hi)
    for arm in args.arms.split(','):
        try:
            result['arms'][arm]=run_arm(args,task,backend,base,problem,arm)
        except Exception:
            result['errors'][arm]=traceback.format_exc()
            traceback.print_exc()
            if args.smoke:raise
    result['status']='error' if result['errors'] else 'complete'
    return result


def fixture_checks(task):
    q,e,w,hi=load_state(Path(task['path']))
    result={}
    rng=np.random.default_rng(5151)
    for a in (1261,1294,1297,1311,1336,1340,1360,1381,1406,1408,1419,1473,1498,1501,1588):
        random=rng.integers(0,128,(a,75),dtype='u1')
        _,err=gauge(random,e)
        result[str(a)]=dict(H16=(a+15)//16,max_diff=err)
    # A short, irregular shape tests every chain and tag kernel. It is not a chemistry run.
    class Proxy:
        def call(self,op,state,*a):
            x=state[0]
            return {},dict(g=np.zeros_like(x,float),h=rng.random(x.shape))
    short={}
    for name,spec in arm_specs().items():
        st,_=project((q[:91],e,w[:1,:15,:4],hi[:1,:4]),Proxy(),spec,True)
        short[name]=audit(st[0],spec)
        for ch in spec:
            if ch["mode"]=="omega":continue
            val=regular_prices(st[0][:17],np.zeros((17,75)),np.ones((17,75)),ch).astype('f4')
            T=np.asarray(ch['tags'][:17],'u2')
            retag(val,T,30-ch['mode'],ch['L'],rng)
            ch['tags'][:17]=T.tolist()
            s=zone(ch)
            x=st[0][:17,s]
            y=regular(x,np.zeros_like(x,float),np.ones_like(x,float),ch,T)
            require(y.shape==x.shape,'retag dimensions')
    for count in range(1,17):
        x=physical(q[:count,:10],q[:count,:10])
        # Every legal terminal-bank size, including a complete quartet in a partial bank.
        z=bank98(x,np.zeros_like(x,float),np.ones_like(x,float),2,8)
        d=pack5(z[:,:5]^z[:,5:])
        for group in checks(12):
            if max(group)<count:require(np.bitwise_xor.reduce(d[group])==0,'tail quartet')
        tag=parity(unpack5(d),tables()[2])
        require((tag==tag[0]).all(),'tail syndrome')
    return dict(gauges=result,short_projection_layouts=short,terminal_rows=list(range(1,17)))

def smoke_resume(args,task,backend,first):
    # Simulate a fresh VM with empty local storage. Insert a torn local pair.
    copy_args=argparse.Namespace(**vars(args))
    copy_args.out=args.out/'restart'
    chk=Ledger(copy_args,task,backend,'base')
    fp=chk.local/'gauge'/'candidate.npz'
    transfer(chk.remote/'gauge'/'metrics.json',fp.with_name('metrics.json'))
    atomic(fp,lambda f:f.write(b'incomplete'))
    again=worker(copy_args,task,backend)
    compare={}
    for name in ['base',*first['arms']]:
        a=first['base'] if name=='base' else first['arms'][name]
        b=again['base'] if name=='base' else again['arms'][name]
        require(a['sha256']==b['sha256'] and a['stages']==b['resumed'],'resume failed')
        ledger=Ledger(copy_args,task,backend,name)
        for k in a['stages']:
            path=ledger.local/k/'candidate.npz'
            rec=json_at(path.with_name('metrics.json'))
            require(sha(path)==rec['sha256']==sha(ledger.remote/k/'candidate.npz'),'replica hash')
            require(sha(path.with_name('metrics.json'))==sha(ledger.remote/k/'metrics.json'),'metrics replica')
            require(max(rec['metrics']['abs_delta_mHa'])<1e-12,'raw comparison')
        compare[name]=dict(stages=b['resumed'],sha256=b['sha256'])
    require(not list(chk.remote.parent.rglob('*.part')),'partial backup files')
    return compare

def launch(args,task,library,folder):
    name=task['name']
    control=folder/(name+'.json')
    result=control.with_suffix('.result.json')
    write_json(control,task)
    cmd=[sys.executable,'-B','-u',str(SELF),'--worker',str(control),'--engine',str(args.engine),
         '--backup',str(args.backup),'--out',str(args.out),'--library',str(library),'--arms',args.arms]
    if args.cpu:cmd.append('--cpu')
    if args.official:cmd.extend(['--official',str(args.official)])
    say('START',name,'projected H1',task['H1'])
    rc=subprocess.call(cmd,env=dict(os.environ,TITAN_OUTPUT=str(args.out/name),TITAN_TF32='0'))
    return dict(result=json_at(result) if result.is_file() else {},rc=rc)

def main():
    args=parser()
    if args.math_host:
        math_host(args)
        return
    if args.worker:
        bind(args.library)
        backend=Backend(args,args.out/'host')
        try:
            result=worker(args,json_at(args.worker),backend)
            write_json(args.worker.with_suffix('.result.json'),result)
        finally:
            backend.close()
            if GPU is not None:
                from lm_engine import finish
                finish()
        if result['errors']:raise RuntimeError('one or more arms failed')
        return
    if args.smoke:
        args.out=(args.out or HERE/'smoke').resolve()
        args.shapes=args.shapes or '11_127_35,12_111_35'
        args.backup=(args.backup or args.out/'local_drive'/'checkpoints'/'7bbe6381f300').resolve()
        require(not args.backup.is_relative_to(Path('/content/drive')),'smoke uses local scratch')
    else:
        args.out=(args.out or args.engine/'runs'/RUN).resolve()
        args.backup=(args.backup or DRIVE).resolve()
        if args.backup==DRIVE:require(DRIVE.parent.is_dir(),'Drive checkpoint parent is not mounted')
    args.arms=args.arms or ('K3_3free_8L13m18_1L12' if args.smoke else 'K0_H1,K2_H4soft_L13,K3_3free_8L13m18_1L12,K1_H4soft,K5_2free_4L13m18_4L12,K4_4free_8L13m18,K7_2free_10L13m18')
    require(set(args.arms.split(',')).issubset(arm_specs()),'unknown arm')
    require(args.workers>0,'nonpositive workers')
    args.out.mkdir(parents=True,exist_ok=True)
    job=args.backup/RUN
    job.mkdir(parents=True,exist_ok=True)
    folder=Path(tempfile.mkdtemp(dir=args.out,prefix='native-'))
    build_info=build(folder)
    say('LINUX',build_info)
    start=time.monotonic()
    backend=Backend(args,folder/'ipc')
    try:
        scan=discover(args,backend)
        write_json(args.out/'discovery.json',scan)
        transfer(args.out/'discovery.json',job/'discovery.json')
        summary=dict(job=RUN,workers=1 if args.smoke else args.workers,script_sha256=sha(SELF),
                     compile=build_info,inputs=backend.inputs,price_table_sha256=PRICE_SOURCES,
                     queue=[z['name'] for z in scan['tasks']],tasks={})
        say('ORDER',summary['queue'])
        if args.smoke:
            require(build_info['peak_children_bytes']<400_000_000,'compiler RSS')
            summary['fixtures']=fixture_checks(scan['tasks'][0])
            for task in scan['tasks']:
                name=task['name']
                first=worker(args,task,backend)
                require(first['status']=='complete' and first['base']['passed'],'baseline smoke')
                detail={}
                for arm in first['arms']:
                    ck=Ledger(args,task,backend,arm)
                    rows={k:json_at(ck.local/k/'metrics.json') for k in first['arms'][arm]['stages']}
                    require('basis147' in rows and 'fixed147_0' in rows,'missing fixed polish')
                    require(rows['regrow98']['details']['sweeps'][0]['kind']=='bank98','missing bank98')
                    detail[arm]=dict(sweeps=rows['regrow98']['details']['sweeps'],
                                     gram=rows['basis147']['details']['gram_max_diff'],
                                     metrics={k:v['metrics'] for k,v in rows.items()})
                summary['tasks'][name]=dict(source=task,result=first,details=detail,
                    restored=smoke_resume(args,task,backend,first))
                write_json(args.out/'partial_results.json',summary)
            summary.update(peak_math_host_bytes=backend.peak,peak_linux_bytes=rss(),torch_imported='torch' in sys.modules,
                           environment={k:os.environ[k] for k in ('TITAN_TF32','NVIDIA_TF32_OVERRIDE','CUDA_VISIBLE_DEVICES',
                                        'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')})
            say('smoke peak bytes',rss(),backend.peak)

            require('torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='' and
                    max(backend.peak,rss())<=240000000,'CPU guard')
    finally:
        backend.close()
    if not args.smoke:
        del backend
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            todo={pool.submit(launch,args,t,folder/'kernels.so',folder):t for t in scan['tasks']}
            for future in concurrent.futures.as_completed(todo):
                task=todo[future]
                try:item=future.result()
                except Exception:item=dict(rc=-1,error=traceback.format_exc())
                summary['tasks'][task['name']]=item
                say('DONE',task['name'],item['rc'])
                write_json(args.out/'summary.json',summary)
                transfer(args.out/'summary.json',job/'summary.json')
    summary['elapsed_s']=round(time.monotonic()-start,3)
    failed=[name for name,rec in summary['tasks'].items() if rec.get('rc',0)]
    summary['status']='FAIL' if failed else 'PASS'
    write_json(args.out/'summary.json',summary)
    transfer(args.out/'summary.json',job/'summary.json')
    if args.smoke:write_json(args.out.parent/'smoke_results.json',summary)
    if failed:raise RuntimeError('failed workers '+str(failed))
    say('COMPLETE',summary['status'],summary['elapsed_s'])



# ===========================================================================
# V10-TITAN job_04de9e: DIRECT-FROM-CONTINUOUS REVERSE-PAIR BANK98 ABSORPTION
# ===========================================================================
CONT_SHAPES = (
    "12_111_35",
    "15_95_27",
    "11_127_33",
    "15_95_29",
    "12_111_33",
    "11_111_39",
    "9_127_45",
    "12_107_34",
)

CONT_SUBS = (
    "V10_job04db_strict_fp32_sub243m",
    "V10_seeds",
    "V10_job04dd_planted_purehigh_sub235m",
    "V10_job04e_prefix_relax_l12_sub235m",
    "V10_job04c_deep_b111_b127_b95",
    "V10_job04dh_lowC_b95_b111_sub225m",
    "V10_job04da_a1024_golden_valley",
)


def gauge_cont_offset(th, tree, off_rad):
    """Exact 0.000000 mHa continuous Givens frame walk placing EVERY angle in [off_rad - pi/2, off_rad + pi/2).
    Uses eps=1e-7 margin so frozen suffix integers (including z_rel = -32 at -pi/2) NEVER trigger a spurious toggle.
    """
    s = np.zeros((len(th), 76), np.uint8)
    out = np.empty_like(th, dtype=np.float64)
    hi_lim = 0.5 * math.pi - 1e-7
    lo_lim = -0.5 * math.pi - 1e-7
    for k in range(74, -1, -1):
        p, c = int(tree[k, 0]), int(tree[k, 1])
        d = 1.0 - 2.0 * (s[:, p] ^ s[:, c]).astype(np.float64)
        rel = (th[:, k] * d - off_rad[:, k] + math.pi) % (2.0 * math.pi) - math.pi
        toggle = ((rel >= hi_lim) | (rel < lo_lim)).astype(np.uint8)
        rel = np.where(rel >= hi_lim, rel - math.pi, np.where(rel < lo_lim, rel + math.pi, rel))
        out[:, k] = off_rad[:, k] + rel
        s[:, p] ^= toggle
    return out, 1.0 - 2.0 * s[:, 0].astype(np.float64)


def find_continuous_seeds(shape_name, backup_dir, engine_dir):
    roots = list(dict.fromkeys([r for r in (backup_dir, DRIVE, engine_dir / "runs") if r is not None and r.is_dir()]))
    cands = []
    for rdir in roots:
        for sub in CONT_SUBS:
            sdir = rdir / sub
            if not sdir.is_dir():
                continue
            for rel in (
                f"{shape_name}/continuous/{shape_name}_high.fit.npz",
                f"{shape_name}/continuous/{shape_name}_high.npz",
                f"{shape_name}/continuous/{shape_name}.npz",
                f"{shape_name}_cont.npz",
                f"{shape_name}_high.npz",
                f"{shape_name}.npz",
            ):
                p0 = sdir / rel
                if p0.is_file():
                    cands.append(p0)
    return cands


def cont_to_car5_proxy(th_h2, g_rad, h_stiff, off_h2_bits):
    """Exact 2nd-order continuous Taylor proxy centered on nearest legal car5_quad integer,
    expressed in Ha^2/rad^2 (same exact STEP^2-normalized units as prices1() and Math.execute('gradient')!).
    """
    off_rad = off_h2_bits.astype(np.float64) * math.pi
    w_rel = (th_h2 - off_rad) / STEP
    q_rel = np.rint(w_rel).astype(int).clip(-32, 31)
    q_near = ((off_h2_bits * 64 + q_rel) % 128).astype(np.uint8)
    h_norm = np.maximum(0.5 * h_stiff, 1e-18)
    g_norm = g_rad / STEP
    g_eff_full = g_norm + 2.0 * h_norm * (q_rel - w_rel)
    g_eff_curv = 2.0 * h_norm * (q_rel - w_rel)
    return q_near, g_eff_full, g_eff_curv, h_norm


def project_omega_pair_cont(q_full_proxy, g_curv_all, h_norm_all, batch_start, smoke=False):
    """Project one (B_{batch_start}, B_{batch_start+1}) L12_m16 omega pair directly from continuous angles!"""
    s = slice(5 * batch_start, 5 * (batch_start + 2))
    z = bank98(q_full_proxy[:, s], g_curv_all[:, s], h_norm_all[:, s], 2 if smoke else 10, 20 if smoke else 44)
    return z


def project_regular_chain_cont(q_full_proxy, g_full_all, h_norm_all, start_b, stop_b, m, L=15, seed=82, smoke=False):
    """Project one contiguous L=15 m20/m18 regular chain directly from continuous angles via bank98 + retag!"""
    ch = dict(start=start_b, stop=stop_b, mode=m, L=L)
    k = 30 - m
    ch["P"] = basis(seed + 13 * start_b + m, k).tolist()
    s = zone(ch)
    n = len(q_full_proxy)
    width = 1 if (stop_b - start_b) == 2 else (stop_b - start_b)
    val = np.ascontiguousarray(regular_prices(q_full_proxy, g_full_all, h_norm_all, ch), "f4")
    rng = np.random.default_rng(seed + 37 * start_b + m)
    a_idx = np.arange(n)
    high_t = rng.integers(1 << k, size=((n + 15) // 16, width), dtype="u2")
    low_t = low_parity(rng.integers(1 << k, size=(16, width), dtype="u2"), L)
    T = np.ascontiguousarray(high_t[a_idx // 16] ^ low_t[a_idx % 16])
    for _ in range(2 if smoke else 8):
        retag(val, T, k, L, rng)
    ch["tags"] = T.tolist()
    z = regular(q_full_proxy[:, s], g_full_all[:, s], h_norm_all[:, s], ch, T)
    if L < 15:
        z = repair(z, g_full_all[:, s], h_norm_all[:, s], ch)
        z = refine_pairs(z, q_full_proxy[:, s], g_full_all[:, s], h_norm_all[:, s], ch)
    return z, ch


def direct_branch_spec(branch_name):
    """Return exact (regular_chains, omega_pairs) for the 4 pure L=15 + L12_m16 branches (ZERO L13!)."""
    if branch_name == "Direct_H1":
        # 3xL12_m16 [10,12,14] + 2x2 L15_m20 [7,8] & [4,5]; B0..B2 free!
        return ([(6, 9, 20, 15), (3, 6, 20, 15)], [10, 12, 14])
    if branch_name == "Direct_H4soft":
        # 4xL12_m16 [8,10,12,14] + 4xL15_m20 [3,4,5,6]; B0..B1 free!
        return ([(2, 7, 20, 15)], [8, 10, 12, 14])
    if branch_name == "Direct_H5m18":
        # 4xL12_m16 [8,10,12,14] + 4xL15_m18 [3,4,5,6]; B0..B1 free! (<240M!)
        return ([(2, 7, 18, 15)], [8, 10, 12, 14])
    if branch_name == "Direct_H6_5L12":
        # 5xL12_m16 [6,8,10,12,14] + 3xL15_m20 [2,3,4]; B0 free! (<239M!)
        return ([(1, 5, 20, 15)], [6, 8, 10, 12, 14])
    raise ValueError(branch_name)


def run_direct_cont_worker(args, shape_name, backend):
    from chemistry import covariance
    from joint_tree_1body import solve_one
    from lambda_floor_polish import context, factors, hprime
    from lm_engine import Problem, cpu, finish, flush, gpu, start as lm_start
    from shared_residue import plan as sr_plan
    from topology import select as topo_select, stiffness as topo_stiffness
    from v9_lock import Lock, StageLM

    r, b, c = map(int, shape_name.split("_"))
    A = N + r * b
    lm_start()
    try:
        problem = Problem()
        u = w = None
        best_ec = 1e9
        best_src = None
        for sp in find_continuous_seeds(shape_name, args.backup, args.engine):
            try:
                with np.load(sp, allow_pickle=False) as z:
                    uu = (z["U"] if "U" in z else z["u"]).astype(float)
                    ww = (z["W"] if "W" in z else z["w"]).astype(float)
                if uu.shape == (r, b, N) and ww.shape == (r, b, c):
                    ec = float(problem.error(gpu(uu), gpu(ww)))
                    if ec < best_ec:
                        best_ec, u, w, best_src = ec, uu, ww, str(sp)
            except Exception:
                pass
        require(u is not None, f"No continuous seed found for {shape_name}")
        say("CONT_SEED", shape_name, f"e_c={best_ec:.4f} mHa", best_src)

        problem.chem.prev = None
        w_c, o_c, _ = problem.chem.correct(u, w)
        ed = topo_select(u, w_c, o_c, problem, f"{shape_name}_04de9e")

        # Extract initial continuous angles & stiffness in Ha^2/rad^2 to run global soften_order targeting 4xL12_m16 suffix!
        tmp = Lock(problem, ed, u, w_c, beta=2.2e-7)
        th_init_gpu, _ = tmp.split(tmp.x)
        u_tmp, aux_tmp = tmp.chart.forward(th_init_gpu)
        h_init = cpu(topo_stiffness(th_init_gpu, gpu(w_c), ed, u_tmp, aux_tmp[0]) * 0.25)
        del tmp; flush()

        # Solve initial H1 proxy on `ed` so we have H1 stiffness for soften_order & bank-4 alignment
        base_m, g0_ctx = context()
        Y0 = factors(u, w_c)
        H0 = hprime(Y0, o_c, base_m)
        one0, o_c0, _ = solve_one(H0, ed, np.zeros((N, 5), dtype=int), sr_plan(0, levels=[]), w_c, o_c, Y0, g0_ctx, bits=7, seed=401, rounds=140, limit=46.99998)
        one0, _ = gauge(one0, ed)
        _, h1_0 = prices1(one0, H0, ed)
        h_all0 = np.vstack([0.45 * h1_0, np.maximum(h_init, 1e-18)])

        # Step 1 (0.000 mHa): Optimize tree edge ordering for 4xL12_m16 + 4xL15_m20 (stiffest in B0..B2, softest in B7..B14!)
        spec_order = arm_specs()["K1_H4soft"]
        first_ord = initial_order(ed, h_all0, 4)
        try:
            first_ord = schedule(ed, h_all0, 4, 1, "hybrid")
        except Exception:
            pass
        perm = soften_order(ed, h_all0, first_ord, spec_order, dict(improve=8, steps=12000, seed=966))
        ed_ord = ed[perm].copy()
        one_ord = one0[:, perm].copy()

        # Exact car5_quad target carrier offsets for ALL A rows
        off_all = offsets(A)             # (A, 75) values in {0, 64}
        off_bits_all = (off_all >> 6)    # (A, 75) values in {0, 1}
        off_h2_bits = off_bits_all[N:]   # (R*B, 75)
        off_h2_rad = off_h2_bits.astype(np.float64) * math.pi

        def eval_prices_on_job(jb):
            th_g, ww_g = jb.split(jb.x)
            jb.anchor()
            uf, aux = jb.chart.forward(th_g)
            hf = topo_stiffness(th_g, ww_g, jb.chart.ed, uf, aux[0]) * 0.5
            af = (jb.y0 @ jb.e0.float()).view(jb.r, jb.c, jb.y0.shape[1])
            gu = jb.p.k("adj", jb.u0.float(), (ww_g.float() @ af).contiguous(), jb.p.sym, GPU.empty_like(jb.u0, dtype=GPU.float32))
            gf = jb.chart.backward(gu.double().view(-1, N), aux)
            return cpu(gf), cpu(hf)

        # Step 2 (0.000 mHa): Pre-cluster rows inside each rho block (and H1) with exact quad93 + Hungarian matching!
        job0 = Lock(problem, ed_ord, u, w_c, beta=2.2e-7)
        e_before = job0.anchor()
        th_raw0 = cpu(job0.split(job0.x)[0])
        th_g0, _ = gauge_cont_offset(th_raw0, ed_ord, off_h2_rad)
        job0.x = job0.join(gpu(th_g0), gpu(w_c))
        g_rad0, h_stiff0 = eval_prices_on_job(job0)
        q_h2_p0, g_eff_f0, _, h_norm0 = cont_to_car5_proxy(th_g0, g_rad0, h_stiff0, off_h2_bits)
        one_fr0, _, _ = frame(one_ord, ed_ord, off_all[:N])
        g1_0, h1_0 = prices1(one_fr0, H0, ed_ord)
        q_all0 = np.vstack([one_fr0, q_h2_p0])
        g_all0 = np.vstack([0.45 * g1_0, g_eff_f0])
        h_all0_m = np.vstack([0.45 * h1_0, h_norm0])
        order = matching(q_all0, ed_ord, g_all0, h_all0_m, spec_order, b, 966, False)
        del job0; flush()

        one_ord = one_ord[order[:N]]
        u_ord = u.reshape(-1, N)[order[N:] - N].reshape(r, b, N)
        w_ord = w_c.reshape(-1, c)[order[N:] - N].reshape(r, b, c)
        one_framed, _, _ = frame(one_ord, ed_ord, off_all[:N])

        # Build master continuous Lock on the pre-clustered, edge-ordered, car5_quad-gauged state!
        job = Lock(problem, ed_ord, u_ord, w_ord, beta=2.2e-7)
        th_raw_np = cpu(job.split(job.x)[0])
        th_gauged, _ = gauge_cont_offset(th_raw_np, ed_ord, off_h2_rad)
        job.x = job.join(gpu(th_gauged), gpu(w_ord))
        e_gauged = job.anchor()
        require(abs(e_gauged - e_before) < 1e-4, f"gauge_cont_offset/row_match drift {e_gauged} vs {e_before}")
        say("CONT_GAUGED_MATCHED", shape_name, f"e_c={e_gauged:.4f} mHa (drift={abs(e_gauged-e_before):.2e})")

        def absorb_continuous(jb, frozen_cols_bool, lm_n=12, lbfgs_n=140):
            """Absorb newly frozen suffix columns using continuous StageLM + BCD + L-BFGS on ALL remaining prefix cols,
            then apply exact 0.000 mHa gauge_cont_offset preserving frozen_cols BIT-FOR-BIT!
            """
            fmask = gpu(frozen_cols_bool, GPU.bool)
            th_ref = jb.split(jb.x)[0][:, fmask].clone()
            jb.active.fill_(True)
            jb.active[:, fmask] = False
            jb.guide.zero_()
            e0 = jb.anchor()
            # BCD on W
            th_c, w_cur = jb.state()
            u_c = cpu(jb.chart.forward(jb.split(jb.x)[0])[0]).reshape(jb.r, jb.b, N)
            w_best = covariance(u_c, w_cur, jb.c, jb.p.M, 6)
            jb.x = jb.join(gpu(th_c), gpu(w_best))
            # StageLM on active prefix!
            lm = StageLM(jb, 80)
            for _ in range(lm_n):
                lm.step()
            jb.x = jb.join(lm.th, lm.w)
            jb.split(jb.x)[0][:, fmask] = th_ref
            jb.solve(lbfgs_n)
            jb.split(jb.x)[0][:, fmask] = th_ref
            # Exact zero-drift re-gauge of continuous prefix (leaving frozen suffix BIT-IDENTICAL!)
            th_now, w_now = jb.state()
            th_rg, _ = gauge_cont_offset(th_now, ed_ord, off_h2_rad)
            require(np.max(np.abs(th_rg[:, frozen_cols_bool] - th_now[:, frozen_cols_bool])) < 1e-12, "gauge_cont modified frozen suffix!")
            th_rg[:, frozen_cols_bool] = th_now[:, frozen_cols_bool]
            jb.x = jb.join(gpu(th_rg), gpu(w_now))
            e1 = jb.anchor()
            return e0, e1

        def clone_job(src_jb, frozen_cols_bool):
            th_s, w_s = src_jb.state()
            nj = Lock(problem, ed_ord, u_ord, w_s, beta=2.2e-7)
            nj.x = nj.join(gpu(th_s), gpu(w_s))
            nj.active.fill_(True)
            nj.active[:, gpu(frozen_cols_bool, GPU.bool)] = False
            nj.anchor()
            return nj

        def finish_branch(branch_name, br_jb, q_h1_br, frozen_bool, spec_br, chain_specs):
            """Install any remaining L=15 regular chains progressively, run gauged v9_lock on free leaders
            directly from the unrounded continuous prefix, then run bank98 regrow98 + rematch + co.fit + polish147!
            """
            q_h1_cur = q_h1_br.copy()
            f_cur = frozen_bool.copy()
            sp_cur = list(spec_br)
            # Install regular chains from right to left (softest first!)
            for (sb, eb, m_val, L_val) in chain_specs:
                g_rad, h_stiff = eval_prices_on_job(br_jb)
                th_h2, w_h2 = br_jb.state()
                q_h2_p, g_eff_f, _, h_norm = cont_to_car5_proxy(th_h2, g_rad, h_stiff, off_h2_bits)
                u_h2 = cpu(br_jb.chart.forward(br_jb.split(br_jb.x)[0])[0]).reshape(r, b, N)
                problem.chem.prev = None
                w_tmp, o_tmp, _ = problem.chem.correct(u_h2, w_h2)
                H_cur = hprime(factors(u_h2, w_tmp), o_tmp, base_m)
                g1_c, h1_c = prices1(q_h1_cur, H_cur, ed_ord)
                q_all_p = np.vstack([q_h1_cur, q_h2_p])
                g_all_p = np.vstack([0.45 * g1_c, g_eff_f])
                h_all_p = np.vstack([0.45 * h1_c, h_norm])
                z_ch, ch_dict = project_regular_chain_cont(q_all_p, g_all_p, h_all_p, sb, eb, m_val, L=L_val, smoke=False)
                s_sl = zone(ch_dict)
                q_h1_cur[:, s_sl] = z_ch[:N]
                # Write exact integer angles into br_jb on s_sl!
                th_new = th_h2.copy()
                z_h2_rel = signed(z_ch[N:])
                th_new[:, s_sl] = off_h2_rad[:, s_sl] + z_h2_rel * STEP
                br_jb.x = br_jb.join(gpu(th_new), gpu(w_h2))
                f_cur[s_sl] = True
                sp_cur.append(ch_dict)
                e0, e1 = absorb_continuous(br_jb, f_cur, lm_n=14, lbfgs_n=150)
                say(shape_name, branch_name, f"chain[{sb}:{eb}] m{m_val} L{L_val}", f"absorb {e0:.3f}->{e1:.3f} mHa")

            # Endgame: freeze ALL suffix followers, run gauged v9_lock DIRECTLY from continuous prefix `th_end`!
            th_end, w_end = br_jb.state()
            q_h2_end = ((off_h2_bits * 64 + np.rint((th_end - off_h2_rad) / STEP).astype(int).clip(-32, 31)) % 128).astype("u1")
            q_full_end = np.vstack([q_h1_cur, q_h2_end])
            audit(q_full_end, sp_cur)
            problem.chem.prev = None
            v2_end = decode(q_h2_end, ed_ord).reshape(r, b, N)
            w_end, o_end, _ = problem.chem.correct(v2_end, w_end)
            st_end = (q_full_end, ed_ord, w_end, o_end + w_end.sum(1))

            task_stub = dict(name=shape_name, sha256=sha(Path(best_src)) if Path(best_src).is_file() else "cont" + shape_name)
            ledger = Ledger(args, task_stub, backend, branch_name)
            state, spec = ledger.step("direct_projected", lambda: (st_end, sp_cur, dict(seed=best_src, e_c_mHa=best_ec)))
            has_free = not bool(f_cur.all())
            if has_free:
                # Start lock_free DIRECTLY from the unrounded continuous prefix `th_end` (zero rounding shock!)
                ledger.step("lm_endgame", lambda: (lock_free(state, spec, problem, th_init_cont=th_end), spec, {}))
                state, spec = ledger.best()
            def regrow(alpha, n):
                st, stats = regrow98(state, backend, spec, alpha, n, False)
                return st, spec, dict(sweeps=stats)
            state, spec = ledger.step("regrow98", lambda: regrow(0.0, 22))
            if has_free and not any(z["metrics"]["passes"] for z in ledger.rows.values()):
                ledger.step("lm_post_regrow", lambda: (lock_free(state, spec, problem), spec, {}))
                state, spec = ledger.best()
            state, spec = ledger.step("rematch", lambda: (rematch(state, spec, backend, args.engine, False), spec, {}))
            def fit(eta, n, cut=0.0196):
                _, a = backend.call("fit", state, n, 14.0, eta, cut)
                return (state[0], state[1], a["w"], a["hi"]), spec, dict(eta=eta, iterations=n)
            state, spec = ledger.step("coupled", lambda: fit(4e-7, 280))
            for i, eta in enumerate((1.2e-6, 5e-7, 1.5e-7, 8e-7, 2e-7, 6e-8)):
                best_m = min(ledger.rows.values(), key=key)["metrics"]
                e1 = best_m["e1_mHa"]
                alpha = (0.11 if e1 > 21.5 else 0.045 if e1 > 19.65 else 0.016 if e1 > 18.3 else 0.004)
                if i >= 4:
                    alpha = (0.013 if i == 4 else 0.028)
                if any(z["metrics"]["passes"] for z in ledger.rows.values()):
                    break
                state, spec = ledger.best()
                state, spec = ledger.step(f"joint_{i}", lambda: regrow(alpha, 10))
                if i == 1 and has_free and not any(z["metrics"]["passes"] for z in ledger.rows.values()) and best_m["e2_mHa"] <= 23.5:
                    ledger.step("lm_mid", lambda: (lock_free(state, spec, problem), spec, {}))
                    state, spec = ledger.best()
                state, spec = ledger.step(f"one_{i}", lambda: (improve_one(state, spec, args.engine, 9), spec, {}))
                state, spec = ledger.step(f"fit_{i}", lambda: fit(eta, 260, 0.01987))
                if ledger.rows[f"fit_{i}"]["metrics"]["passes"]:
                    break
                if i >= 2 and min(v["metrics"]["e2_mHa"] for v in ledger.rows.values()) > 26.5:
                    break
            if any(z["metrics"]["passes"] for z in ledger.rows.values()):
                fixed_polish(ledger, False)
            return ledger.finish()

        # Execute shared reverse-pair L12_m16 suffix absorption: (13,14) -> (11,12) -> (9,10) [-> Direct_H1] -> (7,8) [-> Direct_H4soft, Direct_H5m18] -> (5,6) [-> Direct_H6_5L12]!
        frozen = np.zeros(75, dtype=bool)
        q_h1_shared = one_framed.copy()
        spec_shared = []
        results = {}

        def install_one_omega_pair(start_b, lm_n=14, lbfgs_n=150):
            g_rad, h_stiff = eval_prices_on_job(job)
            th_h2, w_h2 = job.state()
            q_h2_p, _, g_eff_c, h_norm = cont_to_car5_proxy(th_h2, g_rad, h_stiff, off_h2_bits)
            u_h2 = cpu(job.chart.forward(job.split(job.x)[0])[0]).reshape(r, b, N)
            problem.chem.prev = None
            w_tmp, o_tmp, _ = problem.chem.correct(u_h2, w_h2)
            H_cur = hprime(factors(u_h2, w_tmp), o_tmp, base_m)
            _, h1_c = prices1(q_h1_shared, H_cur, ed_ord)
            q_all_p = np.vstack([q_h1_shared, q_h2_p])
            g_all_p = np.vstack([np.zeros_like(h1_c), g_eff_c])
            h_all_p = np.vstack([0.45 * h1_c, h_norm])
            z_pair = project_omega_pair_cont(q_all_p, g_all_p, h_all_p, start_b, smoke=False)
            s_sl = slice(5 * start_b, 5 * (start_b + 2))
            q_h1_shared[:, s_sl] = z_pair[:N]
            th_new = th_h2.copy()
            th_new[:, s_sl] = off_h2_rad[:, s_sl] + signed(z_pair[N:]) * STEP
            job.x = job.join(gpu(th_new), gpu(w_h2))
            frozen[s_sl] = True
            spec_shared.append(dict(start=start_b, stop=start_b + 2, mode="omega", L=12))
            e0, e1 = absorb_continuous(job, frozen, lm_n=lm_n, lbfgs_n=lbfgs_n)
            say("REVERSE_PAIR", shape_name, f"({start_b},{start_b+1}) L12_m16", f"e2: {e0:.4f}->{e1:.4f} mHa")
            return e1

        # Pairs 1, 2, 3: B13..B14, B11..B12, B9..B10
        install_one_omega_pair(13, lm_n=12, lbfgs_n=130)
        install_one_omega_pair(11, lm_n=12, lbfgs_n=130)
        e_k3 = install_one_omega_pair(9, lm_n=15, lbfgs_n=150)

        # Branch 1: Direct_H1 (3xL12 + 4xL15_m20, B0..B2 free!)
        try:
            br1 = clone_job(job, frozen)
            results["Direct_H1"] = finish_branch("Direct_H1", br1, q_h1_shared, frozen, spec_shared, [(6, 9, 20, 15), (3, 6, 20, 15)])
            del br1; flush()
        except Exception:
            results["Direct_H1"] = dict(error=traceback.format_exc())
            traceback.print_exc()

        # Pair 4: B7..B8 (4xL12_m16!)
        e_k4 = install_one_omega_pair(7, lm_n=16, lbfgs_n=160)

        # Branch 2: Direct_H4soft (4xL12 + 4xL15_m20, B0..B1 free -> 240.9M-243.8M!)
        try:
            br2 = clone_job(job, frozen)
            results["Direct_H4soft"] = finish_branch("Direct_H4soft", br2, q_h1_shared, frozen, spec_shared, [(2, 7, 20, 15)])
            del br2; flush()
        except Exception:
            results["Direct_H4soft"] = dict(error=traceback.format_exc())
            traceback.print_exc()

        # Branch 3: Direct_H5m18 (4xL12 + 4xL15_m18, B0..B1 free -> 238.5M-239.9M <240M!)
        try:
            br3 = clone_job(job, frozen)
            results["Direct_H5m18"] = finish_branch("Direct_H5m18", br3, q_h1_shared, frozen, spec_shared, [(2, 7, 18, 15)])
            del br3; flush()
        except Exception:
            results["Direct_H5m18"] = dict(error=traceback.format_exc())
            traceback.print_exc()

        # Pair 5: B5..B6 (5xL12_m16!) -> Branch 4: Direct_H6_5L12 (5xL12 + 3xL15_m20, B0 free -> 237.3M-239.5M <240M!)
        if e_k4 <= 22.5:
            e_k5 = install_one_omega_pair(5, lm_n=18, lbfgs_n=160)
            try:
                br4 = clone_job(job, frozen)
                results["Direct_H6_5L12"] = finish_branch("Direct_H6_5L12", br4, q_h1_shared, frozen, spec_shared, [(1, 5, 20, 15)])
                del br4; flush()
            except Exception:
                results["Direct_H6_5L12"] = dict(error=traceback.format_exc())
                traceback.print_exc()

        return dict(shape=shape_name, seed=best_src, e_c_mHa=best_ec, e_k3_mHa=e_k3, e_k4_mHa=e_k4, branches=results, status="complete")
    finally:
        finish()


def direct_smoke_check():
    """CPU-only verification of gauge_cont_offset (incl. exact z_rel=-32 boundary!) + exact Taylor proxy + all 4 branches."""
    rng = np.random.default_rng(404)
    A = 144
    edges = np.array([(int(rng.integers(0, i)), i) for i in range(1, 76)], dtype=int)
    off_all = offsets(A)
    off_bits = (off_all >> 6)
    off_rad = off_bits.astype(np.float64) * math.pi
    th = rng.uniform(-2.5 * math.pi, 2.5 * math.pi, size=(A, 75))
    th_g, signs = gauge_cont_offset(th, edges, off_rad)
    u1 = dm.reconstruct_u_vectors(th / math.pi, edges)
    u2 = dm.reconstruct_u_vectors(th_g / math.pi, edges)
    require(float(np.max(np.abs(u2 - signs[:, None] * u1))) < 1e-14, "gauge_cont_offset U invariance")
    # Test all 4 branches end-to-end through C++ bank98 + regular + retag + audit!
    g_rad = rng.normal(0.0, 1e-3, size=(A, 75))
    h_stiff = np.exp(rng.uniform(-4.0, 1.0, size=(A, 75)))
    q_proxy, g_eff_f, g_eff_c, h_norm = cont_to_car5_proxy(th_g, g_rad, h_stiff, off_bits)
    report = {}
    for br in ("Direct_H1", "Direct_H4soft", "Direct_H5m18", "Direct_H6_5L12"):
        chains, omegas = direct_branch_spec(br)
        q_cur = q_proxy.copy()
        spec = []
        for ob in omegas:
            sb = ob - 1
            z_p = project_omega_pair_cont(q_cur, g_eff_c, h_norm, sb, smoke=True)
            q_cur[:, 5 * sb : 5 * (sb + 2)] = z_p
            spec.append(dict(start=sb, stop=sb + 2, mode="omega", L=12))
        for (sb, eb, mv, Lv) in chains:
            z_c, ch_d = project_regular_chain_cont(q_cur, g_eff_f, h_norm, sb, eb, mv, L=Lv, smoke=True)
            q_cur[:, zone(ch_d)] = z_c
            spec.append(ch_d)
        aud = audit(q_cur, spec)
        # Verify gauge_cont_offset leaves ALL locked suffix columns BIT-IDENTICAL even at z_rel == -32 boundary!
        frozen = np.zeros(75, dtype=bool)
        for ch in spec:
            frozen[zone(ch)] = True
        th_test = rng.uniform(-2.0 * math.pi, 2.0 * math.pi, size=(A, 75))
        th_test[:, frozen] = off_rad[:, frozen] + signed(q_cur[:, frozen]) * STEP
        # Force explicit worst-case -32 boundary on frozen tail!
        th_test[0, 74] = off_rad[0, 74] - 32 * STEP
        th_test[1, 74] = off_rad[1, 74] + 31 * STEP
        th_rg, _ = gauge_cont_offset(th_test, edges, off_rad)
        suf_drift = float(np.max(np.abs(th_rg[:, frozen] - th_test[:, frozen])))
        require(suf_drift < 1e-13, f"suffix drift {suf_drift}")
        report[br] = dict(followers=len(aud), free_batches=int(15 - sum(c["stop"] - c["start"] for c in spec)), suf_drift=suf_drift)
    return report


def main_direct():
    args = parser()
    if args.math_host:
        math_host(args)
        return
    if args.worker:
        bind(args.library)
        backend = Backend(args, args.out / "host")
        try:
            ctrl = json_at(args.worker)
            res = run_direct_cont_worker(args, ctrl["name"], backend)
            write_json(args.worker.with_suffix(".result.json"), res)
        finally:
            backend.close()
        return
    if args.smoke:
        args.out = (args.out or HERE / "smoke_04de9e").resolve()
        args.out.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=args.out, prefix="native-"))
        build_info = build(folder)
        bind(folder / "kernels.so")
        rep = direct_smoke_check()
        print(json.dumps({"job": RUN, "smoke": "PASS", "linux": build_info, "branches": rep, "script_sha256": sha(SELF)}, indent=2))
        return
    args.out = (args.out or args.engine / "runs" / RUN).resolve()
    args.backup = (args.backup or DRIVE).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    job_dir = args.backup / RUN
    job_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=args.out, prefix="native-"))
    build_info = build(folder)
    say("LINUX", build_info)
    shapes = args.shapes.split(",") if args.shapes else list(CONT_SHAPES)
    summary = dict(job=RUN, workers=args.workers, shapes=shapes, script_sha256=sha(SELF), compile=build_info, tasks={})
    write_json(args.out / "summary.json", summary)
    transfer(args.out / "summary.json", job_dir / "summary.json")

    def run_one(sname):
        control = folder / (sname + ".json")
        res_f = control.with_suffix(".result.json")
        write_json(control, dict(name=sname))
        cmd = [sys.executable, "-B", "-u", str(SELF), "--worker", str(control), "--engine", str(args.engine),
               "--backup", str(args.backup), "--out", str(args.out), "--library", str(folder / "kernels.so")]
        if args.official:
            cmd.extend(["--official", str(args.official)])
        say("START_DIRECT", sname)
        rc = subprocess.call(cmd, env=dict(os.environ, TITAN_OUTPUT=str(args.out / sname), TITAN_TF32="0"))
        return dict(rc=rc, result=json_at(res_f) if res_f.is_file() else {})

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, s): s for s in shapes}
        for f in concurrent.futures.as_completed(futs):
            sn = futs[f]
            try:
                summary["tasks"][sn] = f.result()
            except Exception:
                summary["tasks"][sn] = dict(rc=-1, error=traceback.format_exc())
            summary["elapsed_s"] = round(time.monotonic() - t0, 1)
            write_json(args.out / "summary.json", summary)
            transfer(args.out / "summary.json", job_dir / "summary.json")
            say("DONE_DIRECT", sn, summary["tasks"][sn]["rc"])
    say("COMPLETE_DIRECT", round(time.monotonic() - t0, 1))


if __name__ == "__main__":
    main_direct()
