# SPDX-License-Identifier: Apache-2.0
"""Keep the tested source pin and explicitly check all release differences."""
import json,zipfile,hashlib
from prepare import sha,ROOT
from bundle import source,evidence
import report
tested=ROOT/'repro/compile-source.zip'
def main():
    rebuilt=report.load(ROOT/'receipts/rebuild.json')
    assert rebuilt['source_archive_sha256']==sha(tested)
    source()
    path=ROOT/'source.zip'
    with zipfile.ZipFile(tested) as old,zipfile.ZipFile(path) as new:
        changes=[]
        assert not set(old.namelist())-set(new.namelist())
        for s in new.namelist():
            if s in old.namelist() and old.read(s)==new.read(s):continue
            base='04-google-quantum-vqcc/sota_strike/'+ROOT.name+'/'
            assert s.startswith(base)
            key=s.removeprefix(base)
            assert key in ('METHOD.md','REBUILD.md','orbits.py','report.py','bundle.py','singular.py','receipts/locator_control.json','rebuild.sh')
            if key=='rebuild.sh':
                needle=b'python -B orbits.py'
                assert old.read(s).split(needle)[0]==new.read(s).split(needle)[0] and new.read(s).replace(b'python -B singular.py\n',b'')==old.read(s)
            changes.append(key)
        report.save(ROOT/'receipts/release_delta.json',dict(tested_source_sha256=sha(tested),released_source_sha256=sha(path),same_compiler=True,
            noncompiler_changes=sorted(changes),scope='Only trace labels, new locator diagnostics, documentation, reporting and packaging changed after the compile job started. The compile-only branch, all source inputs, both archives and the lowering code are byte-identical.'))
    report.main()
    evidence()
    manifest=ROOT/'SHA256SUMS.txt'
    for text in manifest.read_text().splitlines():
        digest,name=text.split('  ',1)
        assert sha(ROOT/name)==digest,name
    print('Verified',len(manifest.read_text().splitlines()),'manifest entries.')
if __name__=='__main__':main()
