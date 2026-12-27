# SPDX-License-Identifier: Apache-2.0
"""Package plain-text source and numerical data only. Bind archives by hash."""
from evidence import *
def archive():
    r=record()
    assert r['fixed_numerical_control'] and r['fixed_numerical_control']['identical_numerical_file']
    Path('RESULTS.json').write_text(json.dumps(r,indent=2)+'\n')
    assert 'MATCH: 15 plans and all numerical entries' in Path('regeneration.log').read_text()
    assert 'MATCH: 16 fresh files equal the official-run manifest' in Path('reemit.log').read_text()
    files=set()
    def include(*paths):
        for pat in paths:
            subset=[p for p in Path('.').glob(pat) if p.is_file()]
            assert subset,pat
            files.update(subset)
    include('README.md','NOTICE','LICENSE','RESULTS.json','provenance.json','official-inputs.json','guarded.npz',
        'run.sh','fast_verify.sh','reproduce.sh','*.cc','build.py','group.py','synth.py','reduced.py','tail.py',
        'chem.py','window.py','banks.py','steer.py','retime.py','exacttail.py','omission.py','holes.py','lastblock.py',
        'rejoin.py','select_family.py','emit.py','qualify.py','negative.py','qhdl_screen.py','cotrain.py','gauges.py',
        'screen.py','dense.py','cover38.py','anchor.py','evidence.py','pack_results.py','diagnose.py',
        'seed/**/*','vendor/**/*','plans/*','proto_plans/*','best.*.json','best.*.log','thin*.proof.json',
        'regeneration.log','reemit.log','masks2/report*.json','masks_extra/report*.json','qrom*.json','exact/report*.json','run27/report*.json',
        'paired3/*.json','paired4/*.json','paired13/*.json','joint14/*.json','joined14/*.json','row10/*.json',
        'dense/report.json','bridge1.json','bridge15.json','planted15.json','priority.json','bridge.log','planted15.log',
        'priority.log','planes.log','dense.log','run25.log','run27.log','run28.log','deep.log','exact.log','exact7.log',
        'fixed.*.json','fixed.*.log','cost_training.py','bridge_compile.log','bridge15_compiled/report.json','excluded_trial.proof.json',
        'proto.default.json','proto.receipt.json','proto.proof.json')
    # The seed archive was source-only. Fail closed if anything compiled
    # or unrecognized has landed in any of the included directories.
    allowed={'.py','.cpp','.cc','.h','.md','.json','.plan','.log','.npz','.sh','.txt'}
    for p in files:
        assert p.suffix in allowed or p.name in ('NOTICE','LICENSE'),str(p)
        assert not p.is_symlink() and '__pycache__' not in str(p)
    with zipfile.ZipFile('source.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(files,key=lambda p:p.as_posix()):
            info=zipfile.ZipInfo(path.as_posix(),(2026,12,25,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=(0o100755 if path.suffix=='.sh' else 0o100644)<<16
            z.writestr(info,path.read_bytes())
    with zipfile.ZipFile('source.zip') as z:
        assert z.testzip()==None and len(files)==len(z.namelist())
        assert not any(n.lower().endswith(('.kmb','.kmx','.dll','.so','.exe','.zip')) for n in z.namelist())
        assert all(hashlib.sha256(z.read(p.as_posix())).hexdigest()==digest(p) for p in files)
    paths=[Path(p) for p in ['best.zip','fixed.zip','source.zip','RESULTS.json','README.md','best.receipt.json','best.proof.json','fixed.receipt.json','fixed.proof.json','official-inputs.json']]
    paths+=sorted(Path('best').glob('*'))+sorted(Path('fixed').glob('*'))
    Path('SHA256SUMS.txt').write_text(''.join(f'{digest(f)}  {f.as_posix()}\n' for f in paths))
    print('Source members',len(files),'source SHA-256',digest('source.zip'),'best SHA-256',digest('best.zip'))
if __name__=='__main__':archive()
