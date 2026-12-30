# SPDX-License-Identifier: Apache-2.0
import os,sys,ctypes as ct,subprocess,time,json,functools
from pathlib import Path
from working_set import limit_rss,peak_rss
limit_rss(1010)
HERE=Path(__file__).resolve().parent
assert Path.cwd()==HERE
def mem():
 return tuple(map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits','-i','0']).decode().split(',')))
def gpu():
 global t,handle
 k=ct.WinDLL("kernel32",use_last_error=True)
 k.CreateMutexW.restype=ct.c_void_p
 handle=k.CreateMutexW(None,False,'Local\\VQCC144')
 assert handle and ct.get_last_error()!=183
 assert os.environ['SEARCH144']=='1' and os.environ['CUDA_VISIBLE_DEVICES']=='0'
 assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 assert mem()[0]==0 and mem()[1]>=5200
 import torch as t
 t.set_num_threads(1);t.set_num_interop_threads(1)
 size=t.cuda.get_device_properties(0).total_memory
 t.cuda.set_per_process_memory_fraction((1940<<20)/size)
 t.backends.cuda.matmul.allow_tf32=False
 assert '5050' in t.cuda.get_device_name()
 stats('startup')
def stats(tag):
 if os.getenv('CPU_SEARCH144'):
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and 'torch' not in sys.modules and peak_rss()<=1100000000
    with open('search_cpu.jsonl','a') as f:f.write(json.dumps(dict(tag=tag,time=time.time(),pid=os.getpid(),peak_rss=peak_rss()))+'\n')
    print('CPU search',tag,peak_rss(),flush=True)
    return
 t.cuda.synchronize()
 a,b=mem()
 d=dict(time=time.time(),tag=tag,used_MiB=a,free_MiB=b,max_reserved=t.cuda.max_memory_reserved(),max_allocated=t.cuda.max_memory_allocated(),peak_rss=peak_rss(),pid=os.getpid())
 with open('device.jsonl','a') as f:f.write(json.dumps(d)+'\n')
 print('GPU144',d,flush=True)
 assert a<=2800 and b>=2400 and d['peak_rss']<=1100000000 and d['max_reserved']<=1940<<20
def finish():
 import gc
 gc.collect();t.cuda.empty_cache();stats('before exit')
@functools.lru_cache(None)
def context():
 from receipt92 import Raw,load
 raw=Raw()
 import numpy as np
 if Path('dual144.npz').exists():
    z=np.load('dual144.npz')
    raw.d=z['d'];raw.tilt=z['tilt'].item();raw.gap=z['gap'].item()
    raw.target=raw.M+np.outer(raw.d,raw.d)*(raw.tilt/(raw.d@raw.d))
 else:
    raw.dual()
    np.savez('dual144.npz',d=raw.d,tilt=raw.tilt,gap=raw.gap)
 if os.getenv("CPU_SEARCH144"):return raw,load()
 raw.gtarget=t.as_tensor(raw.target,device='cuda')
 raw.gM=t.as_tensor(raw.M,device='cuda')
 return raw,load()
def diff(raw,y):
 a=t.as_tensor(y,device='cuda')
 err=a.T@a-raw.gtarget
 return err.cpu().numpy(),(a@err).cpu().numpy()
def cov(f,d):
 if not hasattr(f,'gk'):f.gk=t.as_tensor(f.k,device='cuda')
 k=f.gk
 return ((k@t.as_tensor(d,device='cuda')[None])@k.transpose(2,3)).sum(1).cpu().numpy()
def install():
 import transition,grouped,project96,bank98,polish96,joint96,one96,surface96,weights94,fixed_model96
 import numpy as np
 from physics import decode,chart_gradient,unpack,STEP,N
 def derivatives(raw,q,w,tree):
    u=decode(q,tree);y=grouped.y_of(u,w);r,b,c=w.shape
    err,gy=diff(raw,y);gy=gy.reshape(r,c,-1)
    grad=np.empty((len(q),N));mass=np.empty(len(q))
    for j in range(r):
        sl=slice(b*j,b*j+b)
        a=w[j]@y[c*j:c*j+c];mass[sl]=(a*a).sum(1)
        grad[sl]=2*(unpack(w[j]@gy[j])@u[sl,:,None])[:,:,0]
    g,amp=chart_gradient(q,tree,grad)
    return u,y,err,g/STEP,mass[:,None]*amp**2
 for m in list(sys.modules.values()):
    if getattr(m,'__dict__',{}).get('derivatives') is transition.derivatives and m is not transition:m.derivatives=derivatives
 transition.derivatives=derivatives

