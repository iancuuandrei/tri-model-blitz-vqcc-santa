# SPDX-License-Identifier: Apache-2.0
# Modified #164: stop on unexpected compute PID. Adapted #144 interlock and working set control for #146.
import ctypes as ct,os,sys,subprocess,time,json,threading
from pathlib import Path
from working_set import limit_rss,peak_rss
assert Path.cwd()==Path(__file__).resolve().parent
assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
limit_rss(975)
os.environ.update(STRIKE_GPU='1',CUDA_VISIBLE_DEVICES='0',COUPLED_GPU='1',LM_GRAPH='0',CUDA_CACHE_DISABLE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:False')
k=ct.WinDLL("kernel32",use_last_error=True)
k.CreateMutexW.restype=ct.c_void_p
handles=[]
for key in (144,146,142,139,135):
    h=k.CreateMutexW(None,False,'Local\\VQCC'+str(key))
    assert h and ct.get_last_error()!=183,('busy',key)
    handles.append(h)
def sample(tag):
    a,b=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits','-i','0']).decode().split(','))
    with open('logs/hardware.csv','a') as f:f.write(f'{time.time()},{os.getpid()},{tag},{a},{b},{peak_rss()}\n')
    pids={int(v) for v in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits','-i','0']).decode().split() if v.isdigit()}
    if pids-{os.getpid()}:
        with open('logs/contention.jsonl','a') as f:f.write(json.dumps(dict(time=time.time(),own=os.getpid(),others=sorted(pids-{os.getpid()}),total_mib=a))+'\n')
        raise RuntimeError('GPU busy. Releasing own worker.')
    assert a<=2200 and b>=2400 and peak_rss()<=1100000000
    return a,b
a,b=sample('before')
assert a==0 and b>=5200,(a,b)
stop=threading.Event()
def watch():
    while not stop.wait(3):
        try:sample('running')
        except Exception:
            import traceback
            traceback.print_exc()
            os._exit(73)
def start135():
    import torch as t
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    size=t.cuda.get_device_properties(0).total_memory
    t.cuda.set_per_process_memory_fraction((1540<<20)/size)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    assert '5050' in t.cuda.get_device_name()
    from common import log
    log('device',name=t.cuda.get_device_name(),free_mib=b,cap_mib=1540,args=sys.argv)
    sample('startup')
    threading.Thread(target=watch,daemon=True).start()
def release135(tag):
    from lm_engine import flush,stats,t,log,peak
    flush()
    release=getattr(t._C,'_cuda_clearCublasWorkspaces',None)
    if release:release()
    flush()
    log('release',tag=tag,**stats())
    stop.set()
    sample('release')
    assert t.cuda.max_memory_reserved()<=1540<<20 and peak()<1100000000
