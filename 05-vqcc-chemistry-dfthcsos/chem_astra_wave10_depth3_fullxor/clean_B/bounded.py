# SPDX-License-Identifier: Apache-2.0
"""Launch Python under a Windows Job with a hard, inherited aggregate commit cap."""
import ctypes as c
from ctypes import wintypes as t
import os,json,subprocess,sys,time
from pathlib import Path
class Basic(c.Structure):
    _fields_=[('User',c.c_longlong),('Total',c.c_longlong),('Flags',t.DWORD),
              ('Min',c.c_size_t),('Max',c.c_size_t),('Active',t.DWORD),
              ('Affinity',c.c_size_t),('Priority',t.DWORD),('Sched',t.DWORD)]
class Extended(c.Structure):
    _fields_=[('limits',Basic),('io',c.c_ulonglong*6),('limit',c.c_size_t),
              ('joblimit',c.c_size_t),('peak',c.c_size_t),('jobpeak',c.c_size_t)]
def launch(args):
    dll=c.WinDLL('kernel32',use_last_error=True)
    dll.CreateJobObjectW.restype=t.HANDLE
    dll.GetCurrentProcess.restype=t.HANDLE
    dll.SetInformationJobObject.argtypes=[t.HANDLE,c.c_int,c.c_void_p,t.DWORD]
    dll.QueryInformationJobObject.argtypes=[t.HANDLE,c.c_int,c.c_void_p,t.DWORD,c.c_void_p]
    dll.AssignProcessToJobObject.argtypes=[t.HANDLE,t.HANDLE]
    job=dll.CreateJobObjectW(None,None)
    info=Extended();info.limits.Flags=0x300;info.limit=2**31;info.joblimit=2**31
    if not job or not dll.SetInformationJobObject(job,9,c.byref(info),c.sizeof(info)):raise c.WinError(c.get_last_error())
    if not dll.AssignProcessToJobObject(job,dll.GetCurrentProcess()):raise c.WinError(c.get_last_error())
    os.environ.update(TEMP=os.getcwd(),TMP=os.getcwd(),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    start=time.monotonic()
    p=subprocess.run([sys.executable,'-u','-B',*args])
    if not dll.QueryInformationJobObject(job,9,c.byref(info),c.sizeof(info),None):raise c.WinError(c.get_last_error())
    result=dict(peak_process_commit=int(info.peak),peak_job_commit=int(info.jobpeak),cap=int(info.limit),seconds=time.monotonic()-start,exit=p.returncode,arguments=args)
    print(result,flush=True)
    Path('memory-'+Path(args[0]).stem+'.json').write_text(json.dumps(result,indent=2))
    if p.returncode:raise SystemExit(p.returncode)
    assert 0<info.peak<=info.jobpeak<=info.limit
if __name__=='__main__':launch(sys.argv[1:])