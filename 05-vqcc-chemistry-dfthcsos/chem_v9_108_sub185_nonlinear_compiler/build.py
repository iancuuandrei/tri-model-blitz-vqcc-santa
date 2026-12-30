# SPDX-License-Identifier: Apache-2.0
"""Serial native build with all temporary files inside the designated workspace."""
import os,subprocess,psutil,json,time,pathlib
root=pathlib.Path(__file__).resolve().parent
os.chdir(root)
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',TEMP=str(root),TMP=str(root))
args=['g++','-std=c++20','-O3','-march=native','-shared','-static','-o','driver.dll','mixed_cubic.cpp','dag82.cpp']
p=subprocess.Popen(args,creationflags=subprocess.CREATE_NO_WINDOW)
peak=0;peak_sum=0
while p.poll() is None:
    try:
        workers=[psutil.Process(p.pid)]+psutil.Process(p.pid).children(recursive=True)
        mem=[w.memory_info() for w in workers if w.is_running()]
        peak=max(peak,*(v.peak_wset for v in mem),0)
        peak_sum=max(peak_sum,sum(v.rss for v in mem))
    except psutil.NoSuchProcess:pass
    time.sleep(.005)
assert p.returncode==0
result=dict(command=args,observed_peak_wset=peak,observed_process_tree_rss=peak_sum)
print(result)
pathlib.Path('build.json').write_text(json.dumps(result,indent=2))

