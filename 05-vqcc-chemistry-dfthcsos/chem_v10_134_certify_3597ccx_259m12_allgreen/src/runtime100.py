# SPDX-License-Identifier: Apache-2.0
# Modified for Astra 134. See NOTICE.
"""Astra 100 (adapted from Astra 97) adaptation of Astra 89. Build four native engines and restrict one Windows build or audit process and its descendants."""
import ctypes as ct
import os, sys, struct
from pathlib import Path
import subprocess, time

LIMIT = 512 << 20
JOB = None
def restrict(temp):
    global JOB
    if not __debug__ or sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("Run 64-bit Windows Python with assertions enabled")
    sys.dont_write_bytecode=True
    for key in ("TMP","TEMP","TMPDIR"):
        os.environ[key]=str(Path(temp).resolve())
    os.environ.update(CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1")
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS","RAYON_NUM_THREADS","NUMBA_NUM_THREADS"):
        os.environ[key]="1"
    if JOB is not None:return
    # x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION. Windows enforces the job's
    # commit ceiling on the driver, all compiler stages and worker processes.
    kernel=ct.WinDLL("kernel32",use_last_error=True)
    kernel.CreateJobObjectW.restype=ct.c_void_p
    JOB=ct.c_void_p(kernel.CreateJobObjectW(None,None))
    if not JOB:raise ct.WinError(ct.get_last_error())
    buf=ct.create_string_buffer(144)
    proc=ct.c_void_p(-1)
    cpus=ct.c_size_t()
    if not kernel.GetProcessAffinityMask(proc,ct.byref(cpus),ct.byref(ct.c_size_t())):raise ct.WinError(ct.get_last_error())
    first=cpus.value & -cpus.value
    rest=cpus.value-first
    mask=first | (rest & -rest)
    if cpus.value & 0x1400 == 0x1400: mask=0x1400
    struct.pack_into("<I",buf,16,0x200 | 0x10 | 0x100)
    struct.pack_into("<Q",buf,112,460<<20)
    struct.pack_into("<Q",buf,48,mask)
    struct.pack_into("<Q",buf,120,680_000_000)
    if not kernel.SetInformationJobObject(JOB,9,buf,len(buf)):raise ct.WinError(ct.get_last_error())
    if not kernel.AssignProcessToJobObject(JOB,proc):raise ct.WinError(ct.get_last_error())
    if not kernel.SetProcessWorkingSetSizeEx(proc,ct.c_size_t(4<<20),ct.c_size_t(LIMIT),4):
        raise ct.WinError(ct.get_last_error())

def peak():
    import psutil
    p=psutil.Process()
    info=ct.create_string_buffer(144)
    if not ct.windll.kernel32.QueryInformationJobObject(JOB,9,info,len(info),None):raise ct.WinError()
    v=dict(pid=p.pid, peak_rss_bytes=p.memory_info().peak_wset, process_peak_commit_bytes=struct.unpack_from("<Q",info,128)[0],job_peak_commit_bytes=struct.unpack_from("<Q",info,136)[0],
           affinity=p.cpu_affinity(),compute_workers=1,os_threads_including_loader=p.num_threads(), cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    assert v["peak_rss_bytes"]<=LIMIT and v["job_peak_commit_bytes"]<=680_000_000
    assert len(v["affinity"])<=2 and v["cuda_visible_devices"]=="" and "torch" not in sys.modules
    return v

def compile_native(src,tmp):
    import psutil
    tmp=Path(tmp).resolve()
    src=Path(src).resolve()
    os.environ["ASTRA_NATIVE"]=str(tmp)
    stages=[]
    for stem,flags in [(s, ["-O3", "-march=x86-64-v2" if s=="planes89" else "-march=native"]) for s in ("leader","planes89","planes","hybrid77")]:
        cmd=["g++","-std=c++20",*flags,"-mstackrealign","-shared","-static","-o",str(tmp/(stem+".dll")),str(src/(stem+".cpp"))]
        proc=subprocess.Popen(cmd,cwd=tmp,creationflags=subprocess.CREATE_NO_WINDOW)
        obs={}
        driver=psutil.Process()
        while proc.poll() is None:
            current=0
            for p in [driver]+driver.children(recursive=True):
                try:
                    mi=p.memory_info()
                    key=p.name()
                    obs[key]=max(obs.get(key,0),mi.peak_wset)
                    current+=mi.rss
                except psutil.NoSuchProcess:pass
            obs["tree_sampled"]=max(current,obs.get("tree_sampled",0))
            time.sleep(.2)
        assert proc.returncode==0 and max(obs.values())<=LIMIT, (cmd,proc.returncode,obs)
        stages.append(dict(name=stem,flags=flags,peak_rss_bytes=obs,pid=proc.pid,job=peak()))
        print("Compiled",stem,obs,flush=True)
    return stages
