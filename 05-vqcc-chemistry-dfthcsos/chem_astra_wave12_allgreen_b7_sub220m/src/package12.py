# SPDX-License-Identifier: Apache-2.0
"""Build a deterministic source or evidence ZIP and verify the independent replay."""
from pathlib import Path
import hashlib,json,zipfile,sys
from audit12 import inspect,digest
root=Path(__file__).resolve().parents[1]
work=root/'work';logs=root/'logs';release=root/'release'
release.mkdir(exist_ok=True)
def archive(items,out):
    assert len({k for k,p in items})==len(items)
    with zipfile.ZipFile(out,'w') as zip:
        for name,path in sorted(items):
            assert path.is_file()
            z=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
            z.create_system=3;z.external_attr=0o100644<<16
            zip.writestr(z,path.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
def sources():
    items=[]
    for d in ['src','compiler']:
        for p in (root/d).iterdir():
            if p.is_file() and (p.suffix in ('.py','.cc','.sh','.ps1','.sha256') or p.name.startswith(('NOTICE','LICENSE'))):
                items.append((d+'/'+p.name,p))
    for k in ('README.md','NOTICE','NOTICE.wave11','LICENSE','release12.json'):
        items.append((k,root/k))
    for k in ('best','strict'):
        items.append(('parameters/'+k+'/submission.npz',work/k/'submission.npz'))
    archive(items,release/'source.zip')
    print(len(items),'source members',digest(release/'source.zip'))
def complete(replay):
    evidence=[]
    results={}
    for k in ('best','strict'):
        results[k]=inspect(work,k)
        src=work/(k+'.zip');dest=release/(k+'.zip')
        dest.write_bytes(src.read_bytes())
        assert digest(dest)==digest(replay/'work'/(k+'.zip'))
        for ext in ('.proof.json','.compile.json'):
            assert digest(work/(k+ext))==digest(replay/'work'/(k+ext))
        for filename,h in results[k]['members'].items():
            assert digest(replay/'work'/k/filename)==h
        for p in (work/'receipts'/k).iterdir():
            if p.is_file():evidence.append(('receipts/'+k+'/'+p.name,p))
    for k in ('trial12',):
        results[k]=inspect(work,k)
        for p in (work/'receipts'/k).iterdir():
            if p.is_file():evidence.append(('receipts/'+k+'/'+p.name,p))
        evidence.append(('trials/'+k+'.zip',work/(k+'.zip')))
    (work/'audit12.json').write_text(json.dumps(results,indent=2))
    for p in work.glob('*.json'):
        if p.name.startswith(('test','fixture')):continue
        evidence.append(('work/'+p.name,p))
    for p in logs.iterdir():
        if p.is_file() and not p.name.startswith(('test','fixture','pilotflow','nine','native2','native3','smoke')):
            evidence.append(('logs/'+p.name,p))
    for p in replay.joinpath('logs').iterdir():
        if p.is_file():evidence.append(('replay/'+p.name,p))
    for p in work.glob('*.npz'):
        if (p.stem.endswith('joint') or p.stem.startswith(('pack','match','polish','cx','rx','blend','let','tight')) or 'jointc' in p.stem) and not p.name.startswith('fixture'):
            evidence.append(('chemistry/'+p.name,p))
    archive(evidence,release/'evidence.zip')
    print(len(evidence),'evidence members')
    names=['best.zip','strict.zip','source.zip','evidence.zip','METHOD.md']
    (release/'SHA256SUMS.txt').write_text(''.join(f'{digest(release/k)}  {k}\n' for k in names),newline='\n')
    print((release/'SHA256SUMS.txt').read_text())
if __name__=='__main__':
    if sys.argv[1]=='source':sources()
    elif sys.argv[1]=='finish':complete(Path(sys.argv[2]).resolve())
    else:raise ValueError(sys.argv[1])
