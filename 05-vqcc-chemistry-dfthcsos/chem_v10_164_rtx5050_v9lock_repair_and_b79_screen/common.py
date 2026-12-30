# Modified for #164: revised gap target. Originally #113 portable execution. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Portable numerical conventions and on-disk logging for #105 and #110."""
import os,sys,time,hashlib,json,math
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref
from lambda_floor_polish import ROOT,pack,full,I,J,SCALE
N=76
D=len(I)
AIM=3.914904
def peak():
    if os.name=='nt':
        import ctypes as ct
        data=(ct.c_size_t*10)()
        if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),data,ct.sizeof(data)):
            raise ct.WinError()
        return int(data[1])
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,data):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def log(kind,**data):
    rec=dict(time=time.time(),pid=os.getpid(),kind=kind,rss_peak=peak(),**data)
    line=json.dumps(rec,allow_nan=False)
    print(line,flush=True)
    out=Path(os.environ.get('TITAN_OUTPUT',ROOT/'runs'))
    out.mkdir(exist_ok=True,parents=True)
    with open(out/'events.jsonl','a') as f:f.write(line+'\n')
def fixed():
    f=ref.load_fixed_shifts()
    s=full(f['Hsym_lower'].astype(np.float32).astype(float)*SCALE)
    return f,s,float(f['H1_I'])-.5*np.trace(s)
def lambda_h2(w,o):
    return float(.25*np.sum((abs(w).sum(1)+abs(o+w.sum(1)))**2))
def density(base,op,seed=None,n=2200):
    p=old=pack(1.5*np.eye(N)) if seed is None else seed
    h=pack(base)
    age=0
    for i in range(n):
        d,v=np.linalg.eigh(full(p-(op(p)+h)/7.5))
        x=pack((v*d.clip(0,2))@v.T)
        dx=x-old
        if dx@dx<1e-18 and i>15:break
        if (p-x)@dx>0:age=0
        p=x+age/(age+3)*dx
        old=x
        age+=1
    return x

