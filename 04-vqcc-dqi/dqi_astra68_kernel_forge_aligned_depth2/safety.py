"""CPU-only, one logical processor per job. Commit and peak WS checks on Windows."""
import os,sys,time,ctypes as ct,atexit,subprocess
from ctypes import wintypes as w
os.environ['CUDA_VISIBLE_DEVICES']=''
for v in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[v]='1'
sys.dont_write_bytecode=True
tt=time.perf_counter()
if os.name=='nt':
    k=ct.WinDLL("kernel32",use_last_error=True)
    k.GetCurrentProcess.restype=k.CreateJobObjectW.restype=w.HANDLE
    p=w.HANDLE(k.GetCurrentProcess())
    size=ct.c_size_t
    a=size();s=size()
    assert k.GetProcessAffinityMask(p,ct.byref(a),ct.byref(s))
    assert k.SetProcessAffinityMask(p,size((1<<29) if a.value & (1<<29) else (a.value & -a.value)))
    caps=(ct.c_ubyte*144)()
    w.DWORD.from_buffer(caps,16).value=0x200
    size.from_buffer(caps,120).value=320000000
    if not os.environ.get('D68_JOB'):
        h=w.HANDLE(k.CreateJobObjectW(None,None))
        assert k.SetInformationJobObject(h,9,ct.byref(caps),144)
        assert k.AssignProcessToJobObject(h,p),ct.get_last_error()
        os.environ['D68_JOB']='1'
    class Mem(ct.Structure):
        _fields_=[('size',w.DWORD),('fault',w.DWORD),('peak',size),('rss',size),('rest',size*6)]
    def check():
        m=Mem()
        assert ct.windll.psapi.GetProcessMemoryInfo(p,ct.byref(m),ct.sizeof(m))
        assert m.peak < 420000000
        return m.peak
else:
    import resource
    def check():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
def report():
    print('seconds',round(time.perf_counter()-tt,3),'peak_RSS',check(),file=sys.stderr)
    if 'h' in globals():
        assert k.QueryInformationJobObject(h,9,ct.byref(caps),144,None)
        print('peak_job_commit',size.from_buffer(caps,136).value,file=sys.stderr)
atexit.register(report)
if __name__=='__main__':sys.exit(subprocess.run(sys.argv[1:]).returncode)

