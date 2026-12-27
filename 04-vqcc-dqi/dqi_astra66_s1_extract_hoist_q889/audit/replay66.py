# SPDX-License-Identifier: Apache-2.0
"""Portable #66 source audit. Run in a new, empty extraction of s1_audit.zip."""
import hashlib,sys,os,zipfile,subprocess
from pathlib import Path
w=Path(__file__).resolve().parent
os.chdir(w)
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
    OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
    PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',TMP=str(w),TEMP=str(w),TMPDIR=str(w))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def unpack(p,d):
    with zipfile.ZipFile(p) as z:
        for s in z.namelist():
            q=Path(s)
            assert not q.is_absolute() and '..' not in q.parts and ':' not in s
            assert q.suffix.lower() not in ('.kmx','.kmb','.pyd','.dll','.so','.exe')
        z.extractall(d)
def step(*cmd):subprocess.run([sys.executable,'-uB',*cmd],cwd=w,check=True)
def prepare():
    for name in ('original','generator'):
        dest=w/name
        if not dest.exists():
            unpack(w/'s1_generator.zip',dest)
            if name=='original':
                subprocess.run(['git','-c','core.autocrlf=false','apply','-R','--no-index','--whitespace=nowarn',
                    str(w/'s1_patch.diff')],cwd=dest,check=True)
        for line in (dest/'SOURCES.sha256').read_text().splitlines():
            h,n=line.split('  ',1)
            assert sha(dest/n)==h,n
        source=dest/'vendor/dqi_source.zip'
        assert sha(source)=='49e2b331d4008afb724985caf1038765b7a910f08838b590bf6e8fb692772763'
        unpack(source,dest/'stack/conf_build')
    assert (w/'parent55.py').read_bytes()==(w/'original/hoist5.py').read_bytes()
    assert not (w/'original/s1_dual.py').exists()
    assert (w/'generator/s1_dual.py').exists()
if __name__=='__main__':
    prepare()
    if '--smoke' in sys.argv:
        for tag in ('parent','final'):step('roundtrip.py','512','80',tag)
    else:
        for tag in ('parent','final'):step('census.py',tag)
        for name in ('physical.py','local_checks.py','structural.py','blocks.py','six_check.py'):step(name)
        for tag in ('parent','final'):step('roundtrip.py','50160','160',tag)
        step('ledger.py')

