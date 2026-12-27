# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import json,hashlib,zipfile,sys
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def pack(sanity=False):
    files='''LICENSE NOTICE audit.json audit.py env.sh admit.sh fast_verify.sh
    emit.py negative.py qualify.py chem.py gauge.py gauge.json c4.py
    geometry.py tensor.py compose.py pointplans.py recover.py spaces.py spaces.json
    generate38.py structured.py schedule38.py finish.py narrow.py solve38.py solve143.py pad.py relation.py
    relation.cc subalgebra.cc narrow.cc finish.cc pad.cc erase.cc check.py rebuild.sh
    inherited/cuts.cc inherited/tower.cc inherited/exacttail.cc inherited/group.py inherited/synth.py
    inherited/banks.py inherited/window.py inherited/steer.py inherited/retime.py inherited/reduced.py
    inherited/omission.py inherited/gauges.py inherited/guarded.npz inherited/provenance.json
    inherited/holes.py inherited/lastblock.py inherited/meet.cc
    inherited/best.proof.json inherited/best.default.json inherited/seed/plans/factor.npz inherited/plans/factor.npz
    winner.proof.json strict.proof.json official-inputs.json'''.split()
    files+=[str(x) for x in Path('c4seed').glob('*') if x.suffix in ('.plan','.py','.json')]
    for out in ['winner','strict']:
        if sanity:Path(out+'.inputs.json').write_text(json.dumps({x.name:sha(x) for x in Path(out).iterdir()},indent=2)+'\n')
        files.append(out+('.inputs.json' if sanity else '.receipt.json'))
    if not sanity:
        files+='README.md RESULTS.json anatomy.csv details.html verify_all.py record.py pack.py'.split()
        for out in ['winner','strict']:
            files+=[out+'.'+s for s in ['engine.log','verify.log','negative.json','default.json','fe76-source-xor-a.json','fe76-source-xor-b.json']]
        files+=['replay/rebuilt.rebuild.json','replay-strict/rebuilt-strict.rebuild.json','replay.log','strict-replay.log','numeric/sweepa.log','numeric/sweepb.log','numeric/plans/stats.json','recover.log','solve143a.log','solve143b.log','cleanrun/clean.log','own/results.json','exhaustive-negative.json','crosscheck.log']
    archive='replay-source.zip' if sanity else 'source.zip'
    with zipfile.ZipFile(archive,'w') as z:
        for path in sorted(set(files)):
            p=Path(path);assert p.is_file(),path
            assert p.suffix not in ['.kmb','.so','.exe','.dll','.kmx']
            info=zipfile.ZipInfo(p.as_posix(),(2026,12,25,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
            z.writestr(info,p.read_bytes())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip()==None
        if sanity:
            assert not Path('replay').exists()
            z.extractall('replay')
    print(archive,sha(archive),len(files))
    if not sanity:
        # A separate source distribution keeps the strict inputs physically
        # isolated, including for readers who do not run the winner build.
        with zipfile.ZipFile(archive) as src,zipfile.ZipFile('strict-source.zip','w') as dst:
            for info in src.infolist():
                name=info.filename
                if name.startswith(('numeric/','winner.','replay/','recover.','spaces.','pointplans.','compose.','geometry.','replay.log','solve143','audit.','record.','pack.','details.','anatomy.','RESULTS.','erase.')) and name!='solve143.py':
                    continue
                dst.writestr(info,src.read(name))
        with zipfile.ZipFile('strict-source.zip') as t:
            assert t.testzip()==None and 'spaces.json' not in t.namelist()
            assert 'solve143.py' in t.namelist()
            print('strict-source.zip',sha('strict-source.zip'),len(t.infolist()))
if __name__=='__main__':pack('--fresh' in sys.argv)
