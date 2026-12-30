# SPDX-License-Identifier: Apache-2.0
"""Single-process environment. The only writable tree is HERE."""
import os,sys,ctypes,json,hashlib,time,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
KEY=PROJECT/'work/key13'
BANK=PROJECT/'astra/follow_norm'
ARCHIVE=PROJECT/'scratch/release_key13.zip'
N=3133452
os.chdir(HERE)
assert sys.flags.dont_write_bytecode
os.environ['CUDA_VISIBLE_DEVICES']=''
for t in "OPENBLAS_NUM_THREADS MKL_NUM_THREADS OMP_NUM_THREADS RAYON_NUM_THREADS BLIS_NUM_THREADS NUMEXPR_NUM_THREADS OMP_THREAD_LIMIT NUMEXPR_MAX_THREADS POLARS_MAX_THREADS".split():os.environ[t]='1'
for t in "TEMP TMP TMPDIR XDG_CACHE_HOME PYTHONPYCACHEPREFIX PIP_CACHE_DIR NUMBA_CACHE_DIR MPLCONFIGDIR".split():os.environ[t]=str(HERE)
os.environ['QHDL_WORK']=str(HERE/'qhdl')
os.environ['QHDL_INVSQRT_REF_CACHE']=str(HERE/'reference.npz')
os.environ['QHDL_SCRIPTS']=str(PROJECT.parents[2]/'00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts')
sys.path.insert(0,str(PROJECT/'research'))
import guard
sys.path.pop(0)
assert Path(guard.__file__).resolve()==PROJECT/'research/guard.py' and os.name=='nt'
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def peak():
    class Mem(ctypes.Structure):
        _fields_=[('size',ctypes.c_ulong),('Faults',ctypes.c_ulong),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
    c=Mem()
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(c),ctypes.sizeof(c))
    return c.peak
def save(path,data):
    p=Path(path).resolve()
    assert p.is_relative_to(HERE)
    data['peak_rss_bytes']=peak()
    assert peak()<500000000,peak()
    p.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    print(path,peak(),flush=True)
def use(path):
    sys.path.insert(0,str(path))
def frozen():
    assert digest(ARCHIVE)=='757db99a3b6bff98b5d43bf28662ae0b4673a68a2f0bca2746123e297fb98480'
    with zipfile.ZipFile(ARCHIVE) as z:
        tag=b'# Modified for the December 2026 VQCC inverse square root research release.\n'
        assert all(z.read(p.name if p.parent==KEY else 'vendor/'+p.name).replace(tag,b'')==p.read_bytes() for p in [KEY/q for q in z.namelist() if q.endswith('.py') and (KEY/q).exists()])



