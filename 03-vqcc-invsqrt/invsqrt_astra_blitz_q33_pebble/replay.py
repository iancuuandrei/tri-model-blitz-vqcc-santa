# SPDX-License-Identifier: Apache-2.0
"""Isolated rebuild using only an extracted source.zip and Python packages."""
import hashlib,json,subprocess,sys,zipfile,tempfile,os
from pathlib import Path
from time import monotonic

root=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def run():
    start=monotonic()
    z=root/'source.zip'
    tmp=root/'tmp'
    tmp.mkdir(exist_ok=True)
    loc=Path(tempfile.mkdtemp(prefix='rebuild-',dir=tmp))
    assert loc.resolve().is_relative_to(root)
    with zipfile.ZipFile(z) as f:
        assert all((loc/n).resolve().is_relative_to(loc) for n in f.namelist())
        assert not any(n.endswith(('.kmb','.kmx','.npz','.pyc')) for n in f.namelist())
        f.extractall(loc)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
             TMPDIR=str(loc),TMP=str(loc),TEMP=str(loc),PYTHONNOUSERSITE='1')
    env.pop('PYTHONPATH',None)
    group=sys.argv[1:] or ['35']
    log=loc/'rebuild.log'
    with log.open('wb') as f:
        r=subprocess.run([sys.executable,'-B','release.py',*group],cwd=loc,env=env,stdout=f,stderr=subprocess.STDOUT)
    if r.returncode:
        print(log.read_text(errors='replace')[-2400:])
        raise RuntimeError('rebuild failed')
    out=dict(archive=sha(z),elapsed=monotonic()-start,source_files_only=True,comparisons={})
    for folder in sorted(set(p.parent for p in loc.glob('*/invsqrt.kmb'))):
        files={}
        for name in ['parent.kmx','invsqrt.kmx','invsqrt.kmb']:
            v=sha(folder/name)
            assert v==sha(root/folder.name/name)
            files[name]=v
        out['comparisons'][folder.name]=files
    assert len(out['comparisons'])==len([q for q in group if q.isdigit()])
    print(out)
    (root/'rebuild.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':run()
