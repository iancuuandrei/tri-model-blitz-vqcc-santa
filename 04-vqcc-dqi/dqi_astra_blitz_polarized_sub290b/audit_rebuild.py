# SPDX-License-Identifier: Apache-2.0
"""Verify the independent source rebuild, the wrapper-only correction, and exported digests."""
from pathlib import Path
import hashlib,json,zipfile,sys
D=Path('04-google-quantum-vqcc/sota_strike/dqi_astra_q900_17k_gap')
root=Path(__file__).parent.resolve()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def main():
    report={}
    for folder in ('release','recheck'):
        base=root/folder/D
        choice=load(base/'stack/lowering.json')
        circuit=base/choice['selected']
        assert circuit.resolve().is_relative_to(base)
        meta=load(circuit.with_suffix('.resources.json'))
        assert sha(circuit)==choice['sha256']==meta['sha256']
        steps={f.stem:load(f)['sha256'] for f in (base/'stack/local').glob('*.resources.json')}
        steps['raw']=load(base/'stack/full.resources.json')['sha256']
        report[folder]=dict(sha256=meta['sha256'],bytes=circuit.stat().st_size, Q=meta['Q'],static_T=meta['static_T'],checkpoints=steps)
    assert report['release']==report['recheck']
    assert sha(root/'dqi.kmb')==sha(root/'recheck/dqi.kmb')==report['release']['sha256']
    with zipfile.ZipFile(root/'snapshot.zip') as a, zipfile.ZipFile(root/'source.zip') as b:
        changed={name for name in set(a.namelist())|set(b.namelist()) if name not in a.namelist() or name not in b.namelist() or a.read(name)!=b.read(name)}
        def relevant(name):
            if name.startswith('00-alphaevolve-arena/'):return True
            return name.startswith(D.as_posix()+'/') and Path(name).name not in ('account.py','NOTICE','verify-limit.sh','anon_storage.cc','anoncheck.py')
        assert not any(map(relevant,changed)),changed
        index=b.read('SOURCE_SHA256.txt').decode().splitlines()
        assert len(b.namelist())==len(index)+1
        for line in index:
            digest,filename=line.split('  ',1)
            assert hashlib.sha256(b.read(filename)).hexdigest()==digest
        report.update(changes_since_clean_extraction=sorted(changed),core_source_differences=0,source_members=len(index),
                      source_archive=sha(root/'source.zip'),replay_snapshot=sha(root/'snapshot.zip'))
    report['note']='The initially extracted wrapper prepended stack twice when locating the completed circuit. The corrected wrapper checked and exported the existing rebuild using -CheckOnly. No arithmetic or emission sources changed.'
    (root/'rebuild.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['release'],indent=2))
if __name__=='__main__':main()
