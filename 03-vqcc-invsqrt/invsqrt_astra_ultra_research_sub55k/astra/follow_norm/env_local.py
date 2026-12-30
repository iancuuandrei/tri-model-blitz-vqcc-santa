"""This lane's single-threaded, bounded Windows environment."""
import sys,os,pathlib,json,hashlib,time,ctypes
from pathlib import Path
HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
os.chdir(HERE)
os.environ.update(CUDA_VISIBLE_DEVICES='',TMP=str(HERE),TEMP=str(HERE),TMPDIR=str(HERE),XDG_CACHE_HOME=str(HERE),
    OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',RAYON_NUM_THREADS='1',
    BLIS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
if os.name=='nt':
    sys.path.insert(0,str(PROJECT/'research'))
    import guard
    sys.path.pop(0)
    assert Path(guard.__file__).resolve()==(PROJECT/'research/guard.py').resolve()
else:
    import resource
    assert 0<resource.getrlimit(resource.RLIMIT_AS)[0]<=983040*1024
BASE=PROJECT.parents[1]
N=3133452
def use_src(rel='clean'):
    root=(HERE/rel).resolve()
    assert root.is_relative_to(HERE)
    tmp=root/'tmp'
    tmp.mkdir(exist_ok=True,parents=True)
    for k in ('TMP','TEMP','TMPDIR'):os.environ[k]=str(tmp)
    os.environ['QHDL_WORK']=str(tmp/'qhdl')
    os.environ['QHDL_INVSQRT_REF_CACHE']=str(tmp/'reference.npz')
    os.environ['QHDL_SCRIPTS']=str(BASE.parent/'00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts')
    sys.path.insert(0,str(root))
    return root
def peak():
    if os.name=='nt':
        class Mem(ctypes.Structure):
            _fields_=[('size',ctypes.c_ulong),('Faults',ctypes.c_ulong),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
        c=Mem()
        assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(c),ctypes.sizeof(c))
        return c.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(filename,rec):
    t=(HERE/filename).resolve()
    assert t.is_relative_to(HERE)
    t.parent.mkdir(exist_ok=True,parents=True)
    rec['peak_rss_bytes']=peak()
    assert peak()<500000000,peak()
    t.write_text(json.dumps(rec,indent=2)+'\n',encoding='utf8')
    print(filename,peak(),flush=True)
def extract(name):
    import zipfile
    f=HERE/'cube3-clean.zip'
    if not f.exists():f=PROJECT/'source.zip'
    assert digest(f)=='005a29b318bf9780bb79b08c41bb7f31cd36131426a1d26397eaeb2160367658'
    root=(HERE/name).resolve()
    assert root.is_relative_to(HERE) and not root.exists()
    with zipfile.ZipFile(f) as z:
        assert all((root/k).resolve().is_relative_to(root) for k in z.namelist())
        z.extractall(root)
    return root

