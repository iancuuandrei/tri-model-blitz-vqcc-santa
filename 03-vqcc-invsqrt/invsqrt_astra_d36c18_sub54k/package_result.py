# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib, json, zipfile, subprocess, sys, os, shutil, tempfile
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'bundle'
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
dest=ROOT/'source.zip'
def emit():
    names=sorted(p.relative_to(BASE).as_posix() for p in BASE.rglob('*') if p.is_file() and not set(p.relative_to(BASE).parts)&{'tmp','output','__pycache__'} and p.name!='MANIFEST.sha256')
    assert all(not n.endswith(('.kmx','.kmb','.pyd','.dll','.pyc','.npz','.npy')) for n in names)
    manifest=''.join(sha(BASE/n)+'  '+n+'\n' for n in names)
    (BASE/'MANIFEST.sha256').write_bytes(manifest.encode('utf8'))
    with zipfile.ZipFile(dest,'w') as archive:
        for name in sorted(names+['MANIFEST.sha256']):
            info=zipfile.ZipInfo(name,(2026,12,26,0,0,0))
            info.create_system=3
            info.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
            archive.writestr(info,(BASE/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    for name in ['invsqrt.kmb','invsqrt.kmx']:
        shutil.copyfile(BASE/'output'/name,ROOT/name)
    shutil.copyfile(BASE/'METHOD.md',ROOT/'METHOD.md')
    for p in [dest,ROOT/'invsqrt.kmb']:
        p.with_suffix(p.suffix+'.sha256').write_bytes((sha(p)+'  '+p.name+'\n').encode())
    print('archive',sha(dest),dest.stat().st_size,len(names)+1,flush=True)
def verify():
    with tempfile.TemporaryDirectory(dir=ROOT,prefix='extracted-') as name:
        work=Path(name)
        with zipfile.ZipFile(dest) as archive:
            assert archive.testzip() is None
            archive.extractall(work)
        for line in (work/'MANIFEST.sha256').read_text().splitlines():
            h,n=line.split('  ',1)
            assert sha(work/n)==h
        for p in work.rglob('*.py'):
            compile(p.read_bytes(),str(p),'exec')
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable,'-B','build.py'],cwd=work,env=env,check=True)
        for f in ['invsqrt.kmb','invsqrt.kmx','profile.kmb','parent.kmx']:
            assert (work/'output'/f).read_bytes()==(BASE/'output'/f).read_bytes()
        audit=dict(source_sha256=sha(dest),binary_sha256=sha(ROOT/'invsqrt.kmb'),zip_test_ok=True,manifest_ok=True,byte_identity=True,archive_entries=len(archive.namelist()))
        print(audit,flush=True)
        (ROOT/'archive_check.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':
    emit()
    verify()
