# SPDX-License-Identifier: Apache-2.0
"""Single process RTX setup. CPU readers run as separate interpreters."""
import os,sys,ctypes as ct,gc,subprocess
from working_set import limit_rss,peak_rss
limit_rss(1040)
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
import apex
from apex import np,t,gpu,cpu,Engine,Log,Native,Raw,mem,HERE,MIB,N,savejson,digest,clock,Path
import states
S=HERE.parent
A=S/'chem_astra_v6apex_rtx5050_allgreen'
B4=S/'chem_astra_v4apex_rtx5050_allgreen'
SOURCES={37:A/'runs/D',42:A/'runs/A',24:B4/'runs/B28'}
CACHE=S/'chem_v4_council/council_01/chair/femoco_ref_cache.npz'
class Packed(Raw):
    def __init__(self):
        with np.load(CACHE,allow_pickle=False) as z:
            assert str(z['fcidump_sha256'])==apex.FCI
            self.S,self.beta=z['S'],float(z['beta_1'])
            self.base=z['h1_thc']-.5*float(z['electrons'])*self.S+self.beta*np.eye(76)
            self.g0=float(z['energy_upper']-z['ecore']+z['electrons']*self.beta)
            self.M=z['M_shifted']
            self.fixed={k:z[k] for k in ['H1_I','Hsym_lower']}
        self.dual()
def warm(c):
    folder=SOURCES[c]/'continuous/gap_corrected'
    v=states.read(folder)
    assert np.array_equal(v['tie'].ravel(),np.arange(len(v['u'])))
    assert v['w'].shape[-1]==c
    apex.B=v['w'].shape[1]
    return v,digest(folder/'state.json')
def slot():
    k=ct.WinDLL("kernel32",use_last_error=True)
    k.CreateMutexW.restype=ct.c_void_p
    k.CreateMutexW.argtypes=[ct.c_void_p,ct.c_int,ct.c_wchar_p]
    handle=k.CreateMutexW(None,False,"Local\\FeMoCoV5ApexDevice0")
    if not handle or ct.get_last_error()==183: raise RuntimeError("Trainer mutex in use")
    return handle
def flush():
    gc.collect()
    t.cuda.synchronize()
    t.cuda.empty_cache()
def job(name,fn,*args):
    mutex=slot()
    assert mem()==0, 'GPU already in use'
    log=Log(HERE/'runs'/name)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(1)
    t.cuda.init()
    assert "5050" in t.cuda.get_device_name(0)
    t.cuda.set_per_process_memory_fraction(1460*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device='cuda')
    try:
        log('start',stage=True,pid=os.getpid(),python=sys.version,torch=t.__version__,cuda=t.version.cuda,
            gpu=t.cuda.get_device_name(),numpy=np.__version__,tf32=False,cache=digest(CACHE),
            sources={x.name:digest(x) for x in HERE.glob('*.py') if x.name in ('device92.py','apex.py','working_set.py',Path(sys.argv[0]).name,'codes92.py','weights92.py')})
        out=fn(log,Packed(),Native(),*args)
    finally:
        flush()
        log('clear',stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)
    out.update(peak_host_bytes=peak_rss(),sampled_peak_MiB=log.peak,allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB,wall_s=clock()-log.t0)
    savejson(log.path/'report.json',out)
