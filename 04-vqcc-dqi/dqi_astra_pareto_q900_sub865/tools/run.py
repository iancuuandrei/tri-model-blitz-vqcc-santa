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
    with (e/(log+'.log')).open('wb') as f:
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
    if 'gate' in sys.argv:
        step('native',[py,'-Bu',w/'tools/qualify.py'],mb=1250)
    if 'paired' in sys.argv:
        step('paired_test',[py,'-Bu',w/'tools/qualify.py','paired'],mb=950)
    if 'widths' in sys.argv:
        step('widthbuild',[py,'-Bu',src/'widths.py'],src)
        step('bridgebuild',[py,'-Bu',src/'bridges.py'],src)
        step('sweep',[py,'-Bu',w/'tools/qualify.py','widths'],mb=1100)
    if 'official' in sys.argv:
        v=read(e/'prescreen.json')
        assert v['shots']>=30000 and v['circuit_sha256']==sha
        assert v['value_errors']==v['phase_errors']==0 and v['zero_error_score_projection']<310479000000
        assert digest(src/'tmp/workspace_heap.so')=='0f84f86e6320381aae9e2a2d491068ec82f3236e2bc17003f25921aec658b868'
        rows=[]
        for i,salt in enumerate(['','fusion-proof-A','fusion-proof-B']):
            name='official-'+str(i);path=e/(name+'.json')
            if not path.exists():
                step(name,['wsl.exe','-e','bash','verify.sh','--threads','2',str(i)],src,2600)
            f=read(path)
            assert f['circuit_sha256']==sha and f['verified_shots']==102400 and f['num_qubits']==meta['Q']
            assert f['max_toffoli_count']==meta['static_T']
            rows.append(dict(salt=salt,file=path.name,sha256=digest(path),value_errors=f['value_errors'],phase_errors=f['phase_errors'],mean_toffoli=f['toffoli_count'],score=f['score']))
        summary=dict(salts=rows,sha256=sha,shots=307200,
                     value_errors=sum(f['value_errors'] for f in rows),phase_errors=sum(f['phase_errors'] for f in rows),
                     score=sum(f['score'] for f in rows)/3)
        (e/'official.json').write_text(json.dumps(summary,indent=2)+'\n')
    if 'rebuild' in sys.argv:
        target=w/'clean'
        ext=Path(os.environ['NATIVE_KM'])
        assert digest(ext/'kickmix.cp313-win_amd64.pyd')=='a7529c134c6b20202f37384421c928c328144cbfdccd047ca580eb1013235e1e'
        arc=read(e/'archive.json')
        assert digest(w/'source.zip')==arc['sha256']
        for line in (target/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1);assert digest(target/n)==h
        step('rebuild',['pwsh.exe','-NoProfile','-File',target/'build.ps1','-Python',py,'-Official',w.parents[1]/'data/official','-Kickmix',ext,'-Expect',sha],target,2150)
        final=target/read(target/'stack/lowering.json')['selected']
        assert digest(final)==sha and file.stat().st_size==final.stat().st_size
        with file.open('rb') as a,final.open('rb') as b:
            while True:
                block=a.read(2**20)
                assert block==b.read(2**20)
                if not block:break
        (e/'rebuild.json').write_text(json.dumps(dict(sha256=sha,archive=arc['sha256'],bytes=file.stat().st_size,byte_equal=True),indent=2)+'\n')
if __name__=='__main__':main()
