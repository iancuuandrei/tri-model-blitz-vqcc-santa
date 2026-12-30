# SPDX-License-Identifier: Apache-2.0
"""Run from dimension_38 via python -I -B guard.py choose/test.py."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

here=Path(__file__).resolve().parent
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
assert Path.cwd()==here and len(psutil.Process().cpu_affinity())==1
assert os.environ["CUDA_VISIBLE_DEVICES"]==""
assert all(os.environ[k]=="1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"))
for k in ("TEMP","TMP","TMPDIR"):os.environ[k]=str(here)
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def run(args,output=None):
    begin=time.monotonic()
    peak=0
    with subprocess.Popen(args,stdout=output) as p:
        q=psutil.Process(p.pid)
        while p.poll() is None:
            try:
                for child in [q,*q.children(recursive=True)]:
                    peak=max(peak,child.memory_info().peak_wset)
                    if peak>=395_000_000 or time.monotonic()-begin>45:
                        child.kill()
                        raise RuntimeError("guard: RSS/time")
            except psutil.NoSuchProcess:pass
            time.sleep(.025)
        if p.returncode:raise subprocess.CalledProcessError(p.returncode,args)
    return f"{'run' if len(args)==1 else 'build'} {Path(args[-1]).name} sampled_peak_bytes {peak} wall_s {time.monotonic()-begin:.3f}"

pool=Path("../common/parents.txt")
old=Path("../../meta_flip_37/chair/bounded.cpp")
assert digest(pool)=="ee4e27486bf4c8bfe3898fc6a1f31ba1b9bfeb28f01d1369f489b819b70cd984"
assert digest(old)=="619835faa16f1c7c932f834e7e3ed17ed8c529e51551602826e928eed589dbf0"
files=[Path("choose.cpp"),Path("test.cpp"),old]
flags=["g++","-std=c++20","-O3","-march=native","-Wall","-Wextra","-Werror","-Wl,--no-insert-timestamp"]
inputs=[pool,*files,Path("test.py"),old.with_suffix(".hpp"),
        *(Path("../common")/name for name in ("dataset.hpp","abi.hpp","profile.hpp"))]
before={str(f):digest(f) for f in inputs}
objects=[]
status=[]
try:
    for source in files:
        obj=Path(source.stem+".o")
        objects.append(obj)
        status.append(run([*flags,"-c",str(source),"-o",str(obj)]))
    exe=here/"test.exe"
    status.append(run([*flags,*map(str,objects),"-o",str(exe)]))
    with Path("measurements.txt").open("w",encoding="ascii") as f:
        status.append(run([str(exe)],f))
    data=Path("measurements.txt").read_text()
    assert "R38 us_per_pick" in data
    assert before=={str(f):digest(f) for f in inputs}
    info="\n".join([*(path+" "+value for path,value in before.items())," ".join(flags),*status])
    print(info,data,sep="\n")
    Path("evidence.txt").write_text(info+"\n"+data,encoding="ascii",newline="\n")
finally:
    Path("measurements.txt").unlink(missing_ok=True)
    Path("test.exe").unlink(missing_ok=True)
    for obj in objects:obj.unlink(missing_ok=True)
