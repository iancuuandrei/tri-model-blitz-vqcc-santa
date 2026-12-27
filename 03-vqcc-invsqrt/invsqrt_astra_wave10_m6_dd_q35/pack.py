# SPDX-License-Identifier: Apache-2.0
"""Deterministic local archives. Source excludes all cached data and all measurements."""
from pathlib import Path
import json,hashlib,zipfile,sys,os
root=Path(__file__).resolve().parent
os.chdir(root)
sources='''activation affine_erase angles arithmetic bank binary blueprint bm branches build certify clifford core domain endpoint formulae front guard head lanes ledger lift logic oracle polynomial_dd polynomial predict prefix program proof_rewrites rare rebuild router scale sparse stress'''.split()
folders=['output','direct6','dd7','dd6']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def savezip(file,files):
    items=sorted(set(p.as_posix() for p in files))
    assert all(Path(p).resolve().is_relative_to(root) for p in items)
    with zipfile.ZipFile(file,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as w:
        for p in items:
            info=zipfile.ZipInfo(p,(2026,12,26,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.create_system=3
            info.external_attr=(0o100755 if p.endswith('.sh') else 0o100644)<<16
            w.writestr(info,Path(p).read_bytes())
    print(file,sha(file),len(items),flush=True)
def source():
    fs=[Path(i+'.py') for i in sources]+[Path(p) for p in ('LICENSE','NOTICE','README.md','env.sh','check.sh','verify.sh')]
    fs += [p for p in Path('vendor').glob('*.py') if p.name!='imodel.py']
    fs += [p for p in Path('LICENSES').rglob('*') if p.is_file()]
    for p in fs:
        if p.suffix in ('.py','.sh'):assert 'SPDX-License-Identifier: Apache-2.0' in p.read_text(),p
    savezip('source.zip',fs)
def rebuild(dir):
    p=Path(dir).resolve()
    assert p.is_relative_to(root) and not p.exists()
    p.mkdir()
    with zipfile.ZipFile('source.zip') as z:
        assert all((p/x).resolve().is_relative_to(p) and not x.endswith(('.kmb','.kmx','.json','.npz','.npy')) for x in z.namelist())
        z.extractall(p)
    assert not (p/'tmp').exists()
    (p/'archive.sha256').write_text(sha('source.zip'))
def compare(dir):
    p=Path(dir)
    receipt=json.loads((p/'rebuild_receipt.json').read_text())
    assert (p/'archive.sha256').read_text()==sha('source.zip')
    receipt['source_zip_sha256']=sha('source.zip')
    assert set(receipt['jobs'])==set(folders)
    for folder in folders:
        a=receipt['jobs'][folder]
        for name,h in a['sha256'].items():assert h==sha(Path(folder)/name)==sha(p/folder/name),(folder,name,h)
        a['byte_identical']=True
    Path('evidence/rebuild.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('All four KMB, KMX and unreduced KMX outputs match the isolated build.')
if __name__=='__main__':
    if sys.argv[1]=='source':source();rebuild(sys.argv[2])
    if sys.argv[1]=='compare':compare(sys.argv[2])
