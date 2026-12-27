# SPDX-License-Identifier: Apache-2.0
"""Adapted from #47 limit.py with lower per-process and aggregate limits. Launch a native process with an inherited hard Windows job memory limit and print its peak."""
import sys,ctypes as ct,subprocess
from ctypes import wintypes as w
k=ct.WinDLL("kernel32",use_last_error=True)
class Basic(ct.Structure):
    _fields_=[('ppt',ct.c_longlong),('pjt',ct.c_longlong),('flags',w.DWORD),('min',ct.c_size_t),('max',ct.c_size_t),('lim',w.DWORD),('affinity',ct.c_size_t),('priority',w.DWORD),('sched',w.DWORD)]
class Extended(ct.Structure):
    _fields_=[('basic',Basic),('iocounters',ct.c_ulonglong*6),('pmem',ct.c_size_t),('jmem',ct.c_size_t),('ppeak',ct.c_size_t),('jpeak',ct.c_size_t)]
k.CreateJobObjectW.restype=w.HANDLE
h=w.HANDLE(k.CreateJobObjectW(None,None))
l=Extended()
l.basic.flags=0x300
l.pmem=225000000
l.jmem=245000000
def check(x):
    if not x:raise ct.WinError(ct.get_last_error())
check(h)
check(k.SetInformationJobObject(h,9,ct.byref(l),ct.sizeof(l)))
check(k.AssignProcessToJobObject(h,w.HANDLE(-1)))
r=subprocess.run(sys.argv[1:])
check(k.QueryInformationJobObject(h,9,ct.byref(l),ct.sizeof(l),None))
print("WINDOWS_JOB_BYTES",l.jpeak,"PROCESS_PEAK",l.ppeak,"LIMIT",l.jmem,"exit",r.returncode,flush=True)
sys.exit(r.returncode)


