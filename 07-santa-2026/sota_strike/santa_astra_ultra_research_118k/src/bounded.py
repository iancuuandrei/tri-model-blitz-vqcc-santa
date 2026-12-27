"""Launch a native command below a Windows job's per-process commit limit.
No interaction with any PID other than the command and its own children.
Usage: python -B src/bounded.py TAG ARGS...
"""
import os,sys,subprocess,ctypes as ct, time,json
from ctypes import wintypes as W
from pathlib import Path
from core import ROOT,save,env
SZ=ct.c_size_t
class Accounting(ct.Structure):
    _fields_=[(s,ct.c_longlong) for s in 'user kernel user_p kernel_p'.split()]+[(s,W.DWORD) for s in 'faults processes active terminated'.split()]
class Basic(ct.Structure):
    _fields_=[('process',ct.c_longlong),('job',ct.c_longlong),('flags',W.DWORD),('min',SZ),('max',SZ),('active',W.DWORD),('affinity',SZ),('priority',W.DWORD),('sched',W.DWORD)]
class Extended(ct.Structure):
    _fields_=[('basic',Basic),('iocounters',ct.c_ulonglong*6),('limit',SZ),('joblim',SZ),('peak',SZ),('jobpeak',SZ)]
class Memory(ct.Structure):
    _fields_=[('cb',W.DWORD),('faults',W.DWORD)]+[(s,SZ) for s in 'peak working paged pagedmax npaged npagedmax pages pagesmax'.split()]
def run(tag,cmd,limit=350_000_000,cwd=ROOT):
    env()
    if os.name!='nt': raise RuntimeError('This runner requires Windows jobs')
    kernel=ct.WinDLL('kernel32',use_last_error=True)
    def f(name,res,*sig,dll=kernel):
        x=getattr(dll,name);x.argtypes=sig;x.restype=res;return x
    def check(v):
        if not v: raise ct.WinError(ct.get_last_error())
        return v
    job=check(f('CreateJobObjectW',W.HANDLE,ct.c_void_p,W.LPCWSTR)(None,None))
    close=f('CloseHandle',W.BOOL,W.HANDLE)
    setj=f('SetInformationJobObject',W.BOOL,W.HANDLE,ct.c_int,ct.c_void_p,W.DWORD)
    getj=f('QueryInformationJobObject',W.BOOL,W.HANDLE,ct.c_int,ct.c_void_p,W.DWORD,ct.c_void_p)
    assign=f('AssignProcessToJobObject',W.BOOL,W.HANDLE,W.HANDLE)
    resume=f('NtResumeProcess',ct.c_long,W.HANDLE,dll=ct.WinDLL('ntdll'))
    mem=f('K32GetProcessMemoryInfo',W.BOOL,W.HANDLE,ct.c_void_p,W.DWORD)
    x=Extended(); x.basic.flags=0x100; x.limit=limit
    allowed=float(os.environ.get('SANTA_CPU_LIMIT','0'))
    if allowed>0:
        x.basic.flags|=2; x.basic.process=int(allowed*10_000_000)
    check(setj(job,9,ct.byref(x),ct.sizeof(x)))
    if (ROOT/cmd[0]).is_file(): cmd=[str((ROOT/cmd[0]).resolve()),*cmd[1:]]
    start=time.time()
    p=subprocess.Popen(cmd,cwd=cwd,stdout=sys.stdout,stderr=sys.stderr,creationflags=4|subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    # Popen inherits console pipe handles. It does not get any handles to sibling jobs.
    h=int(p._handle)
    try:
        check(assign(job,h))
        if resume(h)!=0: raise RuntimeError('failed to resume process')
    except Exception:
        p.kill();p.wait();close(job);raise
    code=p.wait()
    sec=time.time()-start; m=Memory();m.cb=ct.sizeof(m)
    acct=Accounting()
    ok=mem(h,ct.byref(m),m.cb)
    check(getj(job,9,ct.byref(x),ct.sizeof(x),None))
    check(getj(job,1,ct.byref(acct),ct.sizeof(acct),None))
    close(job)
    rec=dict(command=cmd,start_unix=start,exit=code,wall_s=sec,cpu_s=(acct.user+acct.kernel)/1e7,peak_rss_main=m.peak if ok else None,peak_commit_any=x.peak,commit_limit=limit,processes=acct.processes)
    save('logs/'+tag+'.resource.json',rec)
    print(tag,code,round(sec,3),'wall seconds,',round(rec['cpu_s'],3),'CPU seconds,',rec['peak_rss_main'],'peak primary RSS,',x.peak,'max commit',file=sys.stderr,flush=True)
    if code: raise subprocess.CalledProcessError(code,cmd)
    return rec
if __name__=='__main__':
    args=sys.argv[2:]
    if args[0]=='build':
        compiler=r'C:\msys64\ucrt64\bin\g++.exe'
        os.environ['PATH']=str(Path(compiler).parent)+os.pathsep+os.environ['PATH']
        args=[compiler,'-std=c++20','-O3','-march=native','-Wall','-Wextra','--param=ggc-min-expand=12','--param=ggc-min-heapsize=8192','-static','-Wno-sign-compare','-o','bin/'+args[1]+'.exe','src/'+args[1]+'.cpp']+args[2:]
    run(sys.argv[1],args)
