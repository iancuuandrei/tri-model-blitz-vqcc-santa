# SPDX-License-Identifier: Apache-2.0
"""Build a new native extension and offline circuit from the unpacked release."""
from pathlib import Path
import ctypes as c, ctypes.wintypes as wt, os, json, zipfile, subprocess, sys,time,hashlib
w=Path(__file__).resolve().parents[1]
src=w/'release/offline'
art=w/'evidence'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def cap():
    class Io(c.Structure):
        _fields_=[('k'+str(i),c.c_uint64) for i in range(6)]
    class Basic(c.Structure):
        _fields_=[('ProcessTime',c.c_int64),('JobTime',c.c_int64),('LimitFlags',wt.DWORD),
                  ('MinimumWorkingSet',c.c_size_t),('MaximumWorkingSet',c.c_size_t),
                  ('ActiveProcessLimit',wt.DWORD),('Affinity',c.c_size_t),
                  ('PriorityClass',wt.DWORD),('SchedulingClass',wt.DWORD)]
    class Ext(c.Structure):
        _fields_=[('Basic',Basic),('Io',Io),('ProcessMemoryLimit',c.c_size_t),('JobMemoryLimit',c.c_size_t),
                 ('PeakProcessMemoryUsed',c.c_size_t),('PeakJobMemoryUsed',c.c_size_t)]
    k=c.WinDLL('kernel32',use_last_error=True)
    k.CreateJobObjectW.restype=wt.HANDLE
    k.GetCurrentProcess.restype=wt.HANDLE
    k.AssignProcessToJobObject.argtypes=[wt.HANDLE,wt.HANDLE]
    k.SetInformationJobObject.argtypes=[wt.HANDLE,c.c_int,c.c_void_p,wt.DWORD]
    k.QueryInformationJobObject.argtypes=[wt.HANDLE,c.c_int,c.c_void_p,wt.DWORD,c.c_void_p]
    h=k.CreateJobObjectW(None,None)
    if not h:raise c.WinError(c.get_last_error())
    limits=Ext();limits.Basic.LimitFlags=0x200;limits.JobMemoryLimit=2304<<20
    if not k.SetInformationJobObject(h,9,c.byref(limits),c.sizeof(limits)):raise c.WinError(c.get_last_error())
    if not k.AssignProcessToJobObject(h,k.GetCurrentProcess()):raise c.WinError(c.get_last_error())
    def measure():
        if not k.QueryInformationJobObject(h,9,c.byref(limits),c.sizeof(limits),None):raise c.WinError(c.get_last_error())
        assert limits.JobMemoryLimit==2304<<20
        return dict(job_limit_bytes=limits.JobMemoryLimit,peak_job_commit_bytes=limits.PeakJobMemoryUsed)
    return measure

def check():
    meta=load(art/'portable-archive.json')
    assert sha(w/'release/source.zip')==meta['sha256']
    with zipfile.ZipFile(w/'release/source.zip') as archive:
        for member in archive.namelist():assert archive.read(member)==(src/member).read_bytes(),member
    assert not (art/'portable-rebuild.json').exists()
    return meta

def compare(meta,stats):
    selected=load(src/'stack/lowering.json')['selected']
    f=src/selected
    ref=w/'src'/load(w/'src/stack/lowering.json')['selected']
    assert f.stat().st_size==ref.stat().st_size
    assert sha(f)==sha(ref)==meta['expected_kmb']
    with f.open('rb') as a,ref.open('rb') as b:
        while True:
            x=a.read(1048576)
            assert x==b.read(1048576)
            if not x:break
    path=src/'stack/conf_build/dqi_source/src/pro1_controller_bundle/1_task'
    assert not (path/'official/kickmix.so').exists() and not (path/'verifiers/dqi/verify_submission_dqi.py').exists()
    pyd=src/'tmp/native_src/kickmix.cp313-win_amd64.pyd'
    proof=dict(archive=meta['sha256'],sha256=meta['expected_kmb'],file=selected,bytes=f.stat().st_size,
              native_extension_sha256=sha(pyd),byte_equal=True,official_files_staged=False,
              built_extension_from_bundled_sources=True,**stats)
    with (art/'portable-rebuild.json').open('x') as out:json.dump(proof,out,indent=2)
    print(proof,flush=True)

def main():
    proof=check()
    assert not (src/'stack/conf_build').exists() and not (src/'tmp/native_src').exists()
    stats=cap()
    env=dict(os.environ,PYTHONPATH=str(w/'tmp/build_deps'),PYTHONNOUSERSITE='1',
             PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',PYTHONUTF8='1',LTCG_THREADS='1')
    start=time.monotonic()
    with (art/'portable-build.log').open('xb') as log:
        proc=subprocess.Popen(['pwsh.exe','-NoProfile','-File',src/'build.ps1','-Python',sys.executable],
                               cwd=src,env=env,stdout=log,stderr=subprocess.STDOUT)
        print('Native standalone build',proc.pid,stats(),flush=True)
        status=proc.wait()
    summary=dict(seconds=time.monotonic()-start,**stats())
    print('Native build status',status,summary,flush=True)
    if status:
        print((art/'portable-build.log').read_text(encoding='utf-8',errors='replace')[-2500:]);raise SystemExit(status)
    compare(proof,summary)
if __name__=='__main__':main()

