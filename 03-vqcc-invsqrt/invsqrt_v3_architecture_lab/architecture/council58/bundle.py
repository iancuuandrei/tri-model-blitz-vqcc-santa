# SPDX-License-Identifier: Apache-2.0
"""Create and test a portable snapshot of the measured circuits and proofs.
The public verifier and qhdl are intentionally external dependencies.
"""
import json,sys,hashlib,zipfile,os,subprocess,tempfile
from pathlib import Path
from stage import sha,build
HERE=Path(__file__).resolve().parent
A=HERE.parent
ARCHIVE=A/'invsqrt-neon58.zip'
def get(name):return json.loads((HERE/name).read_bytes())
def files():
    roots=[HERE]+[A/('neon58_'+x['lane']) for x in get('agents.json')if x['terminalStatus']=='completed']
    for root in roots:
        for f in sorted(root.rglob('*')):
            if not f.is_file() or f.is_symlink():continue
            if set(f.relative_to(root).parts)&{'tmp','__pycache__','.git','.venv'}:continue
            if f.suffix not in ('.md','.py','.sh','.json','.kmb','.kmx','.patch','.txt','.sha256') and 'LICENSES' not in f.parts and f.name not in ('LICENSE','NOTICE'):continue
            rel=f.relative_to(A)
            yield f,'architecture/'+rel.as_posix()
            if rel.parts[:2]==('council58','engine') and 'output' not in rel.parts:
                yield f,'architecture/chair/fusion36/'+Path(*rel.parts[2:]).as_posix()
def pack():
    hashes={}
    with zipfile.ZipFile(ARCHIVE,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for f,name in files():
            assert name not in hashes and '..' not in Path(name).parts
            hashes[name]=sha(f)
            z.write(f,name)
        for part in ('skip','engine','u5','skip_u5','../chair/fusion36'):
            root=Path('architecture/council58')/part if '..' not in part else Path('architecture/chair/fusion36')
            z.mkdir((root/'tmp').as_posix()+'/')
        z.writestr('MANIFEST.sha256',''.join(h+'  '+s+'\n'for s,h in sorted(hashes.items())))
    print('pack',len(hashes),ARCHIVE.stat().st_size,sha(ARCHIVE),flush=True)
def verify():
    with tempfile.TemporaryDirectory(prefix='vqcc58-') as name:
        d=Path(name)
        with zipfile.ZipFile(ARCHIVE) as z:
            assert z.testzip() is None
            z.extractall(d)
        for row in (d/'MANIFEST.sha256').read_text().splitlines():
            h,s=row.split('  ',1)
            assert sha(d/s)==h
        here=d/'architecture/council58'
        for part in ('skip','engine','u5','skip_u5'):
            root=here/part
            h=sha(root/'output/invsqrt.kmb')
            data=build(root)
            assert h==data['kmb_sha256']
        for cmd in (['results.py'],['check_merge.py'],['tail_bound.py'],['short_bound.py','--u5'],['short_clean.py','--quick','--u5'],['short_end.py','--quick']):
            z=subprocess.run([sys.executable,'-B']+cmd,cwd=here,capture_output=True)
            if z.returncode:print((z.stdout+z.stderr).decode('utf-8','replace')[-1600:])
            z.check_returncode()
            print('portable test passed',cmd[0],flush=True)
if __name__=='__main__':
    if '--test-only' not in sys.argv:pack()
    if '--pack-only' not in sys.argv:verify()
