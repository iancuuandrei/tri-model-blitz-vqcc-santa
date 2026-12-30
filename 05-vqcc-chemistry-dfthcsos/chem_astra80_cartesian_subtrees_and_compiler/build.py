# SPDX-License-Identifier: Apache-2.0
from common import *
import subprocess,psutil
def run():
    rec={}
    for name in ['planes','hybrid77']:
        args=['g++','-std=c++20','-march=native','-O2','-shared','-static','-o',name+'.dll',name+'.cpp']
        p=subprocess.Popen(args,creationflags=subprocess.CREATE_NO_WINDOW)
        peaks={}
        while p.poll() is None:
            try: procs=[psutil.Process(p.pid)]+psutil.Process(p.pid).children(recursive=True)
            except psutil.NoSuchProcess:break
            for proc in procs:
                try:
                    k=proc.name();peaks[k]=max(peaks.get(k,0),proc.memory_info().peak_wset)
                    assert peaks[k]<500_000_000
                except psutil.NoSuchProcess:pass
            time.sleep(.015)
        assert p.wait()==0
        rec[name]=dict(source=sha(name+'.cpp'),dll=sha(name+'.dll'),args=args,peak_samples=peaks)
    save('results/build.json',dict(peak=check(),compilers=rec))
if __name__=='__main__':run()
