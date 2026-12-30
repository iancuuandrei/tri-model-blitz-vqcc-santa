# SPDX-License-Identifier: Apache-2.0
import subprocess,os,time,psutil,json
from pathlib import Path
w=Path(__file__).resolve().parent
os.chdir(w);os.environ.update(TEMP=str(w),TMP=str(w),TMPDIR=str(w),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
cmd=['g++','-std=c++17','-O3','-march=x86-64-v3','-ffast-math','-static','-shared','-o','tree88.dll','tree88.cpp']
p=subprocess.Popen(cmd,creationflags=subprocess.CREATE_NO_WINDOW)
peaks={}
while p.poll() is None:
    try:
        g=psutil.Process(p.pid)
        for t in [g,*g.children(recursive=True)]:
            peaks[t.name()]=max(peaks.get(t.name(),0),t.memory_info().peak_wset)
    except psutil.NoSuchProcess:pass
    time.sleep(.025)
assert p.wait()==0 and max(peaks.values())<=350000000
Path('build.json').write_text(json.dumps(dict(command=cmd,peak_samples=peaks),indent=2))
print(peaks)
