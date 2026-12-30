# SPDX-License-Identifier: Apache-2.0
"""Build a single-threaded local DLL with a hard private allocation limit."""
import ctypes as c, os, sys, shutil, subprocess, time, json
from pathlib import Path
assert sys.platform=='win32'
os.chdir(Path(__file__).parent)
for key in ('TMP','TEMP','TMPDIR'):os.environ[key]=os.getcwd()
k=c.WinDLL('kernel32',use_last_error=True)
# Job process-memory limit, inherited by the compiler's internal processes.
class Limits(c.Structure):
    _fields_=[('times',c.c_uint64*2),('flags',c.c_uint32),('min',c.c_size_t),('max',c.c_size_t),('limit',c.c_uint32),('affinity',c.c_size_t),('priority',c.c_uint32),('sched',c.c_uint32)]
k.CreateJobObjectW.restype=c.c_void_p
job=c.c_void_p(k.CreateJobObjectW(None,None))
class Extended(c.Structure):_fields_=[('base',Limits),('io',c.c_uint64*6),('limit',c.c_size_t),('other',c.c_size_t*3)]
l=Extended(base=Limits(flags=256),limit=240000000)
if not k.SetInformationJobObject(job,9,c.byref(l),c.sizeof(l)):raise c.WinError(c.get_last_error())
if not k.AssignProcessToJobObject(job,c.c_void_p(-1)):raise c.WinError(c.get_last_error())
args=[shutil.which("g++"),"-std=c++17","-O3","-march=native","-shared","-static","-o","kernels.dll","kernels.cpp"]
import psutil
p=subprocess.Popen(args)
peaks={}
while p.poll() is None:
    for proc in psutil.Process().children(recursive=True):
        try:peaks[proc.pid]=max(proc.memory_info().peak_wset,peaks.get(proc.pid,0))
        except psutil.Error:pass
    time.sleep(.025)
assert p.returncode==0
Path('build.json').write_text(json.dumps(dict(command=args,sampled_peak_bytes=peaks)))
print(args)


