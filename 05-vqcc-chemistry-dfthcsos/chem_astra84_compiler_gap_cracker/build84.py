from core84 import *
import subprocess,psutil
def build():
    cmd=['g++','-std=c++20','-O2','-march=x86-64-v3','-mstackrealign','-fno-tree-vectorize','-shared','-static','-o','rank84.dll','rank84.cpp']
    z=subprocess.Popen(cmd,creationflags=subprocess.CREATE_NO_WINDOW)
    mon=psutil.Process(z.pid);peak={}
    while z.poll() is None:
        try:children=mon.children(recursive=True)
        except psutil.NoSuchProcess:break
        for p in [mon]+children:
            try:peak[p.name()]=max(peak.get(p.name(),0),p.memory_info().peak_wset)
            except psutil.Error:pass
        time.sleep(.025)
    z.wait()
    print(z.returncode,peak)
    assert not z.returncode and max(peak.values())<450000000
    save('runs/build.json',dict(cmd=cmd,peak=peak,source=sha('rank84.cpp'),dll=sha('rank84.dll'),python=rss()))
if __name__=='__main__':build()


