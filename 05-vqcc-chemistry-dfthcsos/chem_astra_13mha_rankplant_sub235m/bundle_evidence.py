# SPDX-License-Identifier: Apache-2.0
"""Package the optional seven-bit experiment separately from the fresh raw generator."""
from evidence import *
from pack_source import files
from report import write
def package():
    finish()
    write()
    roots=set(files)
    roots.update('research.ps1 anchoring.py bounds.py descent.py solver/design.py solver/mixed.py tail_stress.py evidence.py report.py pack_source.py pack_replay.py bundle_evidence.py numeric_check.py'.split())
    for p in Path('solver').rglob('*'):
        if p.suffix in {'.cc','.py'} or p.name=='NOTICE':
            if p.name!='emit47.py':roots.add(p.as_posix())
    logfiles='positive.log retrain.log zip-replay.log zip-replay-retry.log boost.log linked.log origin.log rawsteps.log descent.log tail_stress.log d47.log d47tail.log d38.log raw_b9.verify.log bounds.log anchoring.log chains.log'.split()
    docs=['REPORT.md','errors.html']
    docs.extend(str(p) for p in Path('.').glob('*.json') if not p.name.startswith('coupled_'))
    docs.extend(p for p in logfiles if Path(p).is_file())
    bundle('research.zip',[(f,Path(f)) for f in sorted(roots)]+[('evidence/'+f,Path(f)) for f in sorted(set(docs))])
    for name in ['raw_b9.zip','source.zip','research.zip']:
        with zipfile.ZipFile(name) as a:
            assert a.testzip() is None
            if name!='raw_b9.zip':
                assert all(Path(n).suffix.lower() not in {'.exe','.dll','.so','.kmb','.kmx','.npz','.npy','.plan'} for n in a.namelist())
            print(name,len(a.namelist()),sha(name))
    artifacts=['raw_b9.zip','source.zip','research.zip','REPORT.md','RESULTS.json','replay.json','errors.html','raw_b9.receipt.json']
    Path('SHA256SUMS').write_text(''.join(f'{sha(f)}  {f}\n' for f in artifacts))
if __name__=='__main__':package()
