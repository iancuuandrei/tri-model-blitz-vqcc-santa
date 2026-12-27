# SPDX-License-Identifier: Apache-2.0
"""Collect the explicitly allowed source kit and the measurement receipts."""
from pathlib import Path
import json,hashlib,zipfile,io,sys
R=Path(__file__).resolve().parent
P=R.parent/'dqi_astra_q889_grand_fusion'
src_prefix='04-google-quantum-vqcc/sota_strike/'+R.name+'/'
denied={'.so','.exe','.kmb','.kmx','.dll','.pkl','.npz','.pyc','.whl','.zipx'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(name,data):
    p=Path(name)
    assert not p.is_absolute() and '..' not in p.parts
    assert p.suffix.lower() not in denied,name
    assert not data.startswith(bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf'))
    if data.startswith(b'PK\x03\x04'):
        with zipfile.ZipFile(io.BytesIO(data)) as sub:
            for n in sub.namelist(): check(n,sub.read(n))
def sources():
    parent=P/'source.zip'
    assert sha(parent)==json.loads((R/'parent_source.json').read_text())['parent']
    items=[p for p in R.iterdir() if p.suffix in ('.py','.sh','.cpp','.ps1','.rs') and p.name not in
           {'import_sources.py','package_study.py','lower.py','sources.py','study_view.py','finish_study.ps1','verify_study.py'}]
    items+=[R/f for f in ('NOTICE','LICENSE','METHOD.md','REBUILD.md','tower_terms.json','gf64_layout.json','parent_source.json','stack_source.json','scoring.json','receipts/reference.archived.json','source_history.json','gap.json','stage_diff.csv','receipts/parent/charged.json')]
    items+=list((R/'notices').glob('*'))
    manifest={}
    with zipfile.ZipFile(parent) as old,zipfile.ZipFile(R/'source.zip','w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        def add(n,data):
            assert n not in manifest
            check(n,data)
            z.writestr(n,data)
            manifest[n]=hashlib.sha256(data).hexdigest()
        for name in old.namelist():
            if name.startswith('00-alphaevolve-arena/'):add(name,old.read(name))
        optional='00-alphaevolve-arena/research/sota_repos/manwithacat-kickmix-engine/src/rng.rs'
        if optional not in manifest:add(optional,(R.parents[2]/optional).read_bytes())
        for p in sorted(items):add(src_prefix+p.relative_to(R).as_posix(),p.read_bytes())
        z.writestr(src_prefix+'source_manifest.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(R/'source.zip') as z:
        assert not z.testzip()
        assert all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in manifest.items())
    print('source files',len(manifest))
    (R/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
def evidence():
    measurements=list((R/'receipts').rglob('*.json'))
    names=['gap.json','local_stages.csv','stage_diff.csv','combined_stages.csv','width_stages.csv','results.json','METHOD.md','README.md','REBUILD.md','LICENSE','NOTICE','comparison.html','source_manifest.json','jet/interfaces.json','macros/interfaces.json','pair_test.json','source_history.json']
    for d in ['fusion','stack']:
        for name in ('jet.json','input.json','worker.json','chart_choices.json','stages.json','fusion_counts.json','full.resources.json','lowering.json','emission.log','local/first.resources.json','ablation/plan.json','ablation/q900.resources.json','q900_build.log','q900_screen.log','profile_run.log','q900_initial.log','q900_service.log','q900_low_vm.log','q900_official.log','profile900_run.log','width_final/q889.resources.json'):
            names.append(d+'/'+name)
    measurements += [R/n for n in names if (R/n).is_file()]+list(R.glob('*.log'))
    with zipfile.ZipFile(R/'evidence.zip','w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(measurements):z.write(p,p.relative_to(R).as_posix())
    with zipfile.ZipFile(R/'evidence.zip') as z:assert not z.testzip()
    chosen=json.loads((R/'results.json').read_text())['file']
    display=[R/k for k in ('source.zip','evidence.zip','results.json','stage_diff.csv','combined_stages.csv','README.md','METHOD.md',chosen,'fusion/ablation/q900.kmb','stack/ablation/q900.kmb')]
    (R/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(R).as_posix()}\n'for p in display if p.exists()))
if __name__=='__main__':
    if 'sources' in sys.argv:sources()
    if 'evidence' in sys.argv:evidence()

