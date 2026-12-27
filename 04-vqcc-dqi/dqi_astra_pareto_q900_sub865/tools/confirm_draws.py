# SPDX-License-Identifier: Apache-2.0
"""Serial native builds and simulations, with an explicit admission gate before any WSL call."""
import os,sys,subprocess,hashlib,time,json,ctypes,shutil
from pathlib import Path
w=Path(__file__).resolve().parents[1]
src=w/'src';e=w/'evidence';tmp=w/'tmp'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def headroom(mb):
    class Status(ctypes.Structure):
        _fields_=[('size',ctypes.c_uint32),('load',ctypes.c_uint32)]+[(s,ctypes.c_uint64) for s in ('total','free','swap','commit','totalvirtual','availablevirtual','extended')]
    z=Status();z.size=ctypes.sizeof(z)
    while True:
        assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(z))
        if z.commit>mb*1048576 and z.free>min(mb,1000)*1048576:return
        print('Waiting for RAM',z.free>>20,z.commit>>20,'MiB free and uncommitted',flush=True)
        time.sleep(60)
def step(log,cmd,where=w,mb=1500):
    headroom(mb)
    print(time.asctime(),log,flush=True)
    env=dict(os.environ)
    env.update(TEMP=str(tmp),TMP=str(tmp),PYTHONHASHSEED='0',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    if 'PYTHONPATH' in env:del env['PYTHONPATH']
    with (e/(log+'.log')).open('xb') as f:
        subprocess.run(cmd,cwd=where,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(time.asctime(),log,'finished',flush=True)
def main():
    os.chdir(w)
    py=sys.executable
    ctrl=read(src/'stack/lowering.json')
    file=src/ctrl['selected']
    sha=ctrl['sha256']
    assert digest(file)==sha
    meta=read(file.with_suffix('.resources.json'))
    assert meta['sha256']==sha and meta['Q']==889
    print('Local circuit',file,sha,meta['static_T'],flush=True)
    if 'official' in sys.argv:
        v=read(e/'prescreen.json')
        assert v['shots']>=30000 and v['circuit_sha256']==sha
        assert v['value_errors']==v['phase_errors']==0 and v['zero_error_score_projection']<310479000000
        assert digest(src/'tmp/disk_allocator.so')=='0a727218784c9903c4d5a7bd06cf8edb7645a8928162d37054cdaed756abd949'
        rows=[]
        for i,salt in enumerate(['','fusion-proof-A','fusion-proof-B']):
            name='official-'+str(i);path=e/(name+'.json')
            if not path.exists():
                step(name,['wsl.exe','-d','Ubuntu','-e','bash','verify_storage.sh','--threads','2',str(i)],src,2600)
            f=read(path)
            assert f['circuit_sha256']==sha and f['verified_shots']==102400 and f['num_qubits']==meta['Q']
            assert f['max_toffoli_count']==meta['static_T']
            rows.append(dict(salt=salt,file=path.name,sha256=digest(path),value_errors=f['value_errors'],phase_errors=f['phase_errors'],mean_toffoli=f['toffoli_count'],score=f['score']))
        summary=dict(salts=rows,sha256=sha,shots=307200,
                     value_errors=sum(f['value_errors'] for f in rows),phase_errors=sum(f['phase_errors'] for f in rows),
                     score=sum(f['score'] for f in rows)/3)
        (e/'official.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
