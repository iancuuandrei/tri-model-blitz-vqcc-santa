# Modified for V10-147. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
import ctypes as ct,os,sys,subprocess
from pathlib import Path
assert Path.cwd()==Path(__file__).resolve().parent
os.environ.update(STRIKE_GPU='1',CUDA_VISIBLE_DEVICES='0',COUPLED_GPU='1',LM_GRAPH='0',CUDA_CACHE_DISABLE='1',PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:128')
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
k=ct.WinDLL("kernel32",use_last_error=True)
if not k.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(1020000000),4):raise ct.WinError(ct.get_last_error())
def start135():
    handle=k.CreateMutexW(None,False,'Local\\VQCC147')
    if not handle or ct.get_last_error()==183:raise RuntimeError('GPU mutex')
    assert int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits','-i','0']).strip())==0
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits','-i','0']).strip())
    assert free>=5200,free
    import torch as t
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    size=t.cuda.get_device_properties(0).total_memory
    fraction=min(.32,(1630<<20)/size)
    t.cuda.set_per_process_memory_fraction(fraction)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    assert '5050' in t.cuda.get_device_name()
    from common import log
    log('device',name=t.cuda.get_device_name(),free_mib=free,cap_fraction=fraction,cap_bytes=int(size*fraction),args=sys.argv)
def release135(tag):
    from lm_engine import flush,stats,t,log,peak
    flush()
    release=getattr(t._C,'_cuda_clearCublasWorkspaces',None)
    if release:release()
    flush()
    log('release',tag=tag,**stats())
    assert t.cuda.max_memory_reserved()<=1630<<20 and peak()<1100000000



