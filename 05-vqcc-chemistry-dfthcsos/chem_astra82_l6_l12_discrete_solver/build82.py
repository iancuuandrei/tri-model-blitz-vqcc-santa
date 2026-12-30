# SPDX-License-Identifier: Apache-2.0
"""Run with the system Python with psutil, from this directory."""
import os,subprocess,psutil,json,time,pathlib,hashlib
root=pathlib.Path(__file__).resolve().parent
os.chdir(root)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TMP=str(root),TEMP=str(root),TMPDIR=str(root),
         OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
cmd=['g++','-std=c++17','-O3','-march=x86-64-v3','-Wall','-Wextra','-shared','-static','-o','bank_solver82_v2.dll','bank_solver82.cpp']
p=subprocess.Popen(cmd,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
peaks={}
while p.poll() is None:
    try:procs=[psutil.Process(p.pid)]+psutil.Process(p.pid).children(recursive=True)
    except psutil.NoSuchProcess:break
    for a in procs:
        try:
            k=a.name();peaks[k]=max(peaks.get(k,0),a.memory_info().peak_wset)
            assert peaks[k]<450000000
        except psutil.NoSuchProcess:pass
    time.sleep(.01)
assert p.wait()==0
rec=dict(cmd=cmd,sampled_peaks=peaks,sha256=hashlib.sha256(pathlib.Path('bank_solver82_v2.dll').read_bytes()).hexdigest())
print(rec)
pathlib.Path('results/build.json').write_text(json.dumps(rec,indent=2))

