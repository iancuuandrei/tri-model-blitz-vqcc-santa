# SPDX-License-Identifier: Apache-2.0
"""External byte-for-byte reproduction of the published archive on Windows."""
from pathlib import Path
import ctypes as C,sys,os,zipfile,subprocess,json,time,hashlib
import ctypes.wintypes as W
BASE=Path(__file__).parent.resolve()
archive=BASE/"source.zip"
dest=BASE/sys.argv[1]
assert dest.is_relative_to(BASE)
dest.mkdir()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(set(z.namelist()))
    for n in z.namelist():
        assert (dest/n).resolve().is_relative_to(dest)
        assert not n.lower().endswith(('.npz','.json','.kmb','.kmx','.dll','.exe','.npy'))
    count=len(z.namelist())
    z.extractall(dest)
tmp=dest/'tmp';tmp.mkdir()
env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",TEMP=str(tmp),TMP=str(tmp))
env.pop('PYTHONPATH',None)
runs=[]
bootstrap="""
import sys,ctypes as C,runpy,os
from pathlib import Path
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
class M(C.Structure):
    _fields_=[('cb',C.c_uint32),('faults',C.c_uint32),('peak',C.c_size_t),('other',C.c_size_t*7)]
m=M();m.cb=C.sizeof(m)
assert C.windll.psapi.GetProcessMemoryInfo(C.c_void_p(-1),C.byref(m),m.cb)
Path('tmp/native_peak.txt').write_text(str(m.peak))
"""
def go(args):
    with open(tmp/(args[0]+'.'+str(len(runs))+'.log'),'wb') as log:
        start=time.monotonic()
        proc=subprocess.run([sys.executable,'-B','-c',bootstrap]+args,cwd=dest,env=env,stdout=log,stderr=subprocess.STDOUT)
        assert proc.returncode==0,(args,proc.returncode,log.name)
        peak=int((tmp/'native_peak.txt').read_text())
        assert 0<peak<(5<<29)
        runs.append(dict(args=args,peak_working_set_bytes=peak,elapsed=time.monotonic()-start,exit_code=proc.returncode))
        print(runs[-1],flush=True)

go(['rebuild.py','manifest']);go(['verify_logic.py']);go(['build.py','--folder','output']);go(['ledger.py','output']);go(['rebuild.py'])
checks={}
for n in ('invsqrt.kmb','invsqrt.kmx','parent.kmx','stages.json'):
    p=dest/'output'/n;orig=BASE/'src/output'/n
    assert p.read_bytes()==orig.read_bytes()
    checks[n]=sha(p)
doc=dict(result='PASS',python=sys.version,interpreter=sys.executable,source_zip_sha256=sha(archive),
         source_file_count=count,extracted_to=str(dest),identical_files=checks,commands=runs)
(BASE/'rebuild_receipt.json').write_text(json.dumps(doc,indent=2)+'\n')
print(checks)

