# SPDX-License-Identifier: Apache-2.0
import os,sys,ctypes as ct,atexit,time,json
from pathlib import Path
assert __debug__ and sys.platform=="win32" and ct.sizeof(ct.c_void_p)==8
base=Path(__file__).resolve().parent
def no_gpu(name,args):
    if name=="import" and args[0].split('.')[0] in ('torch','cupy','cuda'):raise RuntimeError('GPU module prohibited')
    if name=="open" and isinstance(args[0],str) and args[0].lower().endswith("guarded.npz"):raise PermissionError()
sys.addaudithook(no_gpu)
os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
for t in "OMP OPENBLAS MKL NUMEXPR BLIS RAYON NUMBA".split():os.environ[t+"_NUM_THREADS"]="1"
sys.dont_write_bytecode=True
cap=218000000
os.environ['RSS159']=str(cap)
k=ct.WinDLL("kernel32",use_last_error=True)
p=ct.c_void_p(-1)
if not k.SetProcessWorkingSetSizeEx(p,ct.c_size_t(1<<20),ct.c_size_t(cap),4):raise ct.WinError(ct.get_last_error())
def check():
    lo,hi,flags=ct.c_size_t(),ct.c_size_t(),ct.c_ulong()
    assert k.GetProcessWorkingSetSizeEx(p,ct.byref(lo),ct.byref(hi),ct.byref(flags))
    assert 0<hi.value<=220000000 and flags.value&4,(hi.value,flags.value)
    v=(ct.c_size_t*11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(p,v,ct.sizeof(v))
    assert v[1]<=240000000 and 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']==''
    return dict(ws_cap_bytes=hi.value,flags=flags.value,peak_rss_bytes=v[1])
start=check()
def finish():
    data=dict(argv=sys.argv,pid=os.getpid(),start=start,ts_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**check())
    fn=Path(os.environ.get('PEAK161',base/'logs/peak.jsonl'))
    if fn.parent.is_dir():
        with fn.open('a') as f:f.write(json.dumps(data)+'\n')
atexit.register(finish)
