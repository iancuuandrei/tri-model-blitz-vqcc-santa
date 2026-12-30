# Modified by FeMoCo #132, Apache-2.0. See NOTICE.
# Modified #133 for 2800 MiB ceiling and .34 fraction.
# SPDX-License-Identifier: Apache-2.0
import os,subprocess,time,sys,ctypes as ct,gc,json
from pathlib import Path
from common import peak,log,save,ROOT
os.environ.update(STRIKE_GPU='1',CUDA_VISIBLE_DEVICES='0',COUPLED_GPU='1',LM_GRAPH='0',PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:128')
def sample():
    return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).strip())
def guard(t=None):
    for i in range(41):
        free=sample() if t is None else t.cuda.mem_get_info()[0]//1048576
        if free>=2400:return free
        if i==40:raise RuntimeError('free VRAM below threshold for 20 min')
        log('pause',free_mib=free)
        time.sleep(30)
def boot():
    free=guard()
    import torch as t
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    size=t.cuda.get_device_properties(0).total_memory
    fraction=min(.34,2800*1048576/size,float(os.getenv('CAP133_MIB','2800'))*1048576/size)
    t.cuda.set_per_process_memory_fraction(fraction)
    t.backends.cuda.matmul.allow_tf32=False
    assert '5050' in t.cuda.get_device_name()
    log('device',name=t.cuda.get_device_name(),free_mib=free,cap_fraction=fraction,cap_bytes=int(size*fraction))
    return t
def done(t,tag):
    gc.collect()
    t.cuda.synchronize()
    release=getattr(t._C,'_cuda_clearCublasWorkspaces',None)
    if release:release()
    t.cuda.empty_cache()
    info=dict(tag=tag,rss=peak(),allocated=t.cuda.memory_allocated(),reserved=t.cuda.memory_reserved(),max_allocated=t.cuda.max_memory_allocated(),max_reserved=t.cuda.max_memory_reserved())
    log('release',**info)
    save('receipts/device_'+tag+'.json', info)
    assert not info['allocated'] and not info['reserved']
    assert info['max_reserved']<=2800*1048576
    assert peak()<280000000
if __name__=='__main__':
    t=boot()
    def probe():
        from discrete import Problem,Grid,cpu,np,stats
        p=Problem()
        with np.load('exports/start.npz') as z:
            g=Grid(p,z['angle_words'][76:],z['W'],z['tree_edges'])
            print(p.error(g.u.view(11,127,76),g.w),stats(),peak(),flush=True)
    try:probe()
    finally:done(t,'probe')


