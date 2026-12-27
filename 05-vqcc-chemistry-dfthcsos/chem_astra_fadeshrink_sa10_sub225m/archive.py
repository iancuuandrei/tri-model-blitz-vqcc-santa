# SPDX-License-Identifier: Apache-2.0
import hashlib,json,sys,zipfile
from pathlib import Path
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def bundle(path,items):
    with zipfile.ZipFile(path,'w') as archive:
        for name,f in items:
            info=zipfile.ZipInfo(name,(2026,12,26,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=(0o100755 if f.suffix=='.sh' else 0o100644)<<16
            archive.writestr(info,Path(f).read_bytes())
    with zipfile.ZipFile(path) as a:
        assert len(a.infolist())==len(items) and a.testzip() is None
        for name,f in items:assert a.read(name)==f.read_bytes()
def archive(path):
    names=['default','fade-76-a-13fb','fade-76-b-719c']
    reports=[json.loads(Path(path+'.'+name+'.json').read_text()) for name in names]
    runs=[json.loads(Path(path+'.'+name+'.run.json').read_text()) for name in names]
    assert all(r==reports[0] for r in reports)
    assert len({r['derived_seed'] for r in runs})==3
    proof=json.loads(Path(path+'.proof.json').read_text())
    p=Path(path)
    files=[p/'submission.npz']+[p/f'angle_k_{k}.kmb' for k in range(15)]
    assert [sha(f) for f in files]==[proof['submission_npz_sha256']]+[r['sha256'] for r in proof['loaders']]
    out=Path(path+'.zip')
    bundle(out,[('dfthcsos/'+f.name,f) for f in files])
    receipt=dict(zip_sha256=sha(out),sha256={f.name:sha(f) for f in files},
        total_shots=sum(r['verified_shots'] for r in reports),canonical_sha256=reports[0]['submission_sha256'],runs=runs)
    Path(path+'.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(out,receipt['zip_sha256'],receipt['total_shots'],'shots',flush=True)
if __name__=='__main__':archive(sys.argv[1])
