# SPDX-License-Identifier: Apache-2.0
"""Utilities for R38 isolated, one-core runs under guard.py. No external writes."""
from pathlib import Path
import os,sys,json,hashlib,time,subprocess as sp,psutil
root=Path(__file__).resolve().parents[1]
chair=root/'chair'
old=root.parent/'meta_flip_37'
tmp=root/'tmp'
res=root/'results'
com=root/'common'
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
assert os.environ['CUDA_VISIBLE_DEVICES']==''
assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'))
assert len(psutil.Process().cpu_affinity())==1
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
for k in ('TEMP','TMP','TMPDIR'):os.environ[k]=str(tmp)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def save(f,x):Path(f).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
def run(*a,timeout=140,capture=False):
    a=list(map(str,a))
    start=time.monotonic();peak=0
    with sp.Popen(a,cwd=root,stdout=sp.PIPE if capture else None,text=True)as p:
        q=psutil.Process(p.pid)
        while p.poll() is None:
            try:
                for ch in [q,*q.children(recursive=True)]:
                    peak=max(peak,ch.memory_info().peak_wset)
                    if peak>=395_000_000:ch.kill();raise MemoryError(peak)
                if time.monotonic()-start>timeout:
                    for ch in q.children(recursive=True):ch.kill()
                    p.kill();raise TimeoutError(a)
            except psutil.NoSuchProcess:pass
            time.sleep(.04)
        if p.returncode:raise sp.CalledProcessError(p.returncode,a)
        if capture:return p.stdout.read()
    return dict(sampled_peak_rss_bytes=peak,wall_s=round(time.monotonic()-start,3))
flags=['g++','-std=c++20','-march=native','-O3','-Wall','-Wextra','-Wl,--no-insert-timestamp','-I'+str(root),'-I'+str(old)]
def compile_obj(path,name,more=()):
    obj=tmp/(name+'.o')
    cost=run(*flags,*more,'-c',path,'-o',obj,timeout=300)
    print('compile',name,cost,flush=True)
    return obj
