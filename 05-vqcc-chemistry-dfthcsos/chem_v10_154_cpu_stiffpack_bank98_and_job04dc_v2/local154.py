# SPDX-License-Identifier: Apache-2.0
"""Only our own working set is capped. No GPU or network."""
import os,sys,ctypes as ct,atexit,time,json,importlib.util
from pathlib import Path
assert os.name=='nt'
here=Path(__file__).resolve().parent
assert here==Path.cwd()
k32=ct.WinDLL("kernel32",use_last_error=True)
if not k32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2**20),ct.c_size_t(210000000),4):raise ct.WinError()
os.environ.update(CUDA_VISIBLE_DEVICES='',COUPLED_GPU='0',TITAN_OUTPUT=str(here),TMP=str(here),TEMP=str(here))
for k in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS'.split():os.environ[k]='1'
sys.dont_write_bytecode=True
def peak():
 v=(ct.c_size_t*11)()
 assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),v,ct.sizeof(v))
 return int(v[1])
start=time.monotonic()
@atexit.register
def receipt():
 r=dict(pid=os.getpid(),args=sys.argv,torch='torch' in sys.modules,seconds=time.monotonic()-start,peak_rss_bytes=peak())
 with open('rss.jsonl','a') as f:print(json.dumps(r),file=f)
 print(r,flush=True)
 assert not r['torch'] and r['peak_rss_bytes']<=240000000
root=here.parent
s150=next(root.glob('chem_v10_150_*'))
s144=next(root.glob('chem_v10_144_*'))
official=root.parent/'data/official/verifiers'
original=root/'chem_v10_a100_overnight/job_04dc_v10_a100_bank98_mega_sub240m.py'
v2=here/(original.stem+'_v2.py')
def init(path=v2):
 spec=importlib.util.spec_from_file_location('job154',path)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 engine=m.engine_root(None)
 m.imports(engine,official)
 assert Path(m.dm.__file__).is_relative_to(official)
 libs={}
 fns={}
 for name,dll in zip('conditional98 coset93 price98 five assign_chains tag_costs quad93 ten'.split(),
                     'bank98 coset93 price98 soft144 tags144 tags144 quad96 pair96'.split()):
    if dll not in libs:libs[dll]=ct.CDLL(str(s144/(dll+'.dll')))
    fns[name]=getattr(libs[dll],name)
 methods=m.SimpleNamespace(**fns)
 # Use upstream signatures on the split Windows builds.
 import inspect
 fn=inspect.getsource(m.bind).replace('LIB = ct.CDLL(str(lib))','LIB = lib')
 exec(fn,m.__dict__)
 m.bind(methods)
 m.dlls={k:m.sha(s144/(k+'.dll')) for k in libs}
 return m,engine
def source(c):
 return s150/('candidate_stiffpack.npz' if c==35 else 'chem/topo_car5_37.npz')
if __name__=='__main__':
 m,engine=init(original)
 print(m.dlls,m.load_state(source(35))[2].shape,m.dm.__file__,m.ref.PACKAGED_FCIDUMP)

