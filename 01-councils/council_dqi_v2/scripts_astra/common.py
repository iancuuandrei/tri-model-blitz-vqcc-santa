"""Blind Council 5. All inputs are read-only and pinned. No binary circuit I/O."""
import os, sys, json, zipfile, hashlib, ctypes, atexit, time
from pathlib import Path
for key in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS VECLIB_MAXIMUM_THREADS'.split():
    os.environ[key]='1'
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
BASE=Path(__file__).resolve().parent
OUT=BASE/'measurements'
OUT.mkdir(exist_ok=True)
DATA=Path(os.environ.get('DQI_BASE',r'D:\tri-model-blitz\04-google-quantum-vqcc'))
SRC=DATA/'sota_strike/dqi_astra_wave11_q889_sub303b'
VER=DATA/'data/official/verifiers/dqi'
ZIP=SRC/'source.zip'
EVID=SRC/'evidence.zip'
VERIFY=VER/'verify_submission_dqi.py'
REF=VER/'dqi_reference_circuit.py'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
pins={ZIP:'7ff5af6fe753b63a8f8d2bf8ace4601648c5c0135c677452fd42eb9558dc365a',
      EVID:'7787fd644974b522a0db3ce65d65c81ba3a351ae50ae840674d7511a8e5200aa',
      VERIFY:'f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65',
      REF:'2b8e1b80a806157c333a7e308eaf2499ee09de499efbc05875202c327959959e'}
def archive(p):
    assert sha(p)==pins[p]
    return zipfile.ZipFile(p)
def dump(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
start=time.monotonic()
if os.name=='nt':
    from ctypes import wintypes as w
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.GetCurrentProcess.restype=w.HANDLE
    proc=w.HANDLE(k.GetCurrentProcess())
    size=ctypes.c_size_t
    affinity,system=size(),size()
    assert k.GetProcessAffinityMask(proc,ctypes.byref(affinity),ctypes.byref(system))
    assert k.SetProcessAffinityMask(proc,size((1 << 14) if affinity.value & (1 << 14) else (affinity.value & -affinity.value)))
    class Mem(ctypes.Structure):
        _fields_=[('cb',w.DWORD),('faults',w.DWORD),('peak',size),('rss',size),('rest',size*6)]
    def peak():
        m=Mem()
        assert ctypes.windll.psapi.GetProcessMemoryInfo(proc,ctypes.byref(m),ctypes.sizeof(m))
        return m.peak
    # Address-space commit limit is in addition to the peak RSS checks.
    k.CreateJobObjectW.restype=w.HANDLE
    job=w.HANDLE(k.CreateJobObjectW(None,None))
    caps=(ctypes.c_ubyte*144)()
    w.DWORD.from_buffer(caps,16).value=0x100
    size.from_buffer(caps,112).value=154*1024**2
    assert k.SetInformationJobObject(job,9,ctypes.byref(caps),144)
    assert k.AssignProcessToJobObject(job,proc),ctypes.get_last_error()
else:
    import resource
    def peak(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
def check():
    n=peak()
    if n>=190000000:raise MemoryError(n)
    return n
def report():
    n=check()
    print('peak RSS bytes',n,'seconds',round(time.monotonic()-start,2),flush=True)
    if Path(sys.argv[0]).name and Path(sys.argv[0]).stem not in ('','-c','-'):
        dump(Path(sys.argv[0]).stem+'.rss.json',dict(peak_rss_bytes=n,seconds=round(time.monotonic()-start,2)))
atexit.register(report)
