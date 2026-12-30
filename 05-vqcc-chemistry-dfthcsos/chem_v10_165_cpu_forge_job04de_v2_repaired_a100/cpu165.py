# SPDX-License-Identifier: Apache-2.0
import os,sys,ctypes as ct,atexit,json,hashlib
from pathlib import Path
assert __debug__ and sys.platform=='win32'
ROOT=Path(__file__).resolve().parent
os.environ['CUDA_VISIBLE_DEVICES']=''
for t in ('OPENBLAS','MKL','OMP','NUMEXPR','BLIS','GOTO'):os.environ[t+'_NUM_THREADS']='1'
os.environ['TEMP']=os.environ['TMP']=str(ROOT/'logs')
class NoGpu:
    def find_spec(self,name,*args):
        if name.split('.')[0] in ('torch','cupy','cuda'):raise ImportError(name)
sys.meta_path.insert(0,NoGpu())
k=ct.windll.kernel32
p=ct.c_void_p(-1)
if not k.SetProcessWorkingSetSizeEx(p,ct.c_size_t(1048576),ct.c_size_t(185000000),4):raise ct.WinError()
def memory():
    lo,hi,flag=ct.c_size_t(),ct.c_size_t(),ct.c_ulong()
    assert k.GetProcessWorkingSetSizeEx(p,ct.byref(lo),ct.byref(hi),ct.byref(flag))
    assert flag.value&4 and hi.value<=185000000
    buf=(ct.c_size_t*11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(p,buf,ct.sizeof(buf))
    assert buf[1]<=220000000 and not {'torch','cuda','cupy'}.intersection(sys.modules)
    return dict(pid=os.getpid(),argv=sys.argv,cap_requested=185000000,cap_effective=hi.value,peak_rss_bytes=buf[1],torch_imported=False,cuda_imported=False,cupy_imported=False,threads=1)
@atexit.register
def finish():
    with (ROOT/'logs/peak.jsonl').open('a') as f:print(json.dumps(memory()),file=f)
memory()
def sha(b):return hashlib.sha256(b).hexdigest()
import numpy as np

