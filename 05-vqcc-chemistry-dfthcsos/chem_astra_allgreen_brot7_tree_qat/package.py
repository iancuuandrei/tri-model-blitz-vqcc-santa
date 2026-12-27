# SPDX-License-Identifier: Apache-2.0
"""Package only scripts, licenses, descriptions, manifests and optional measured checksums."""
from pathlib import Path
import zipfile,hashlib,json,sys
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def emit():
    names='LICENSE NOTICE NOTICE.astra NOTICE.previous one.cc raw.py density.py dual.py initialize.py fit.py shrink.py fresh.py continuous.py angles.py evaluate.py onebody.py rank.py gate.py topology.py batch.py angular.py anneal.py progressive.py consensus.py polish.py search.py strict.py baseline.py refine.py confirm.py bound.py audit.py replay.py package.py'.split()
    names.extend(['clean_full.py','middle.py','dead.py','environment.py','replay45.py','summarize.py','additional.py'])
    if Path('environment.json').exists():names.append('environment.json')
    if Path('NOTICE.fade').exists():names.append('NOTICE.fade')
    if Path('METHOD.md').exists():names+=['METHOD.md']
    if Path('TRAINING.md').exists():names+=['TRAINING.md']
    if Path('inputs.json').exists():names+=['inputs.json']
    if Path('expected.json').exists():old=json.loads(Path('expected.json').read_text())
    else:old={}
    checks='reference.npz density.npy fresh186.npz fresh155.npz fresh139.npz fresh127.npz fit48.npz long48.npz cut45.npz fit45.npz long45.npz full45.npz full48.npz edit45.npz edit48.npz edit45-measured.npz edit45t-measured.npz edit48-measured.npz edit48t-measured.npz'.split()
    if not old or '--refresh' in sys.argv:
        hashes={k:sha(k) for k in checks if Path(k).is_file()}
        for k,v in old.items():assert hashes.get(k)==v,k
        Path('expected.json').write_text(json.dumps(hashes,indent=2)+'\n')
    names.extend(['expected.json','relaxed_batch.py','tight.py'])
    names += [p.as_posix() for p in Path('loader').iterdir() if p.suffix in ('.cc','.inc','.py','.sh','.sha256') or p.name.startswith('NOTICE')]
    assert all(not n.endswith(('.npz','.npy','.dll','.so','.exe','.kmb','.plan')) for n in names)
    with zipfile.ZipFile('source.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(names):
            p=Path(name)
            content=p.read_bytes()
            if p.suffix=='.py':compile(content,name,'exec')
            item=zipfile.ZipInfo(name,(2026,12,26,0,0,0))
            item.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(item,content)
    with zipfile.ZipFile('source.zip') as z:
        assert not z.testzip() and sorted(z.namelist())==sorted(names)
        for k in names:assert z.read(k)==Path(k).read_bytes(),k
        if '--clean' in sys.argv:
            d=Path('clean')
            d.mkdir()
            z.extractall(d)
    print('source.zip',len(names),sha('source.zip'),flush=True)
if __name__=='__main__':emit()
