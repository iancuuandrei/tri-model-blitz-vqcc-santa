# SPDX-License-Identifier: Apache-2.0
"""Package the source kit and the evidence separately. The KMB stays outside both."""
from pathlib import Path
from prepare import ROOT,REPOS,SOURCE,KIT,PAIR,PROJECT,JET,sha
import io,hashlib,zipfile,json,sys
common=PROJECT.parent
skip={'ja_terms.py','jb_terms.py'}
deny={'.kmb','.kmx','.dll','.so','.exe','.pyc','.pkl','.whl','.o','.a','.lib','.pyd'}
def check(source,report):
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None
        for item in z.infolist():
            p=Path(item.filename)
            assert not p.is_absolute() and '..' not in p.parts
            assert p.name not in skip and p.suffix.lower() not in deny
            report['files']+=1
            if p.suffix.lower()=='.zip' or p.name=='source_zip':
                report['archives']+=1
                check(io.BytesIO(z.read(item)),report)
def pack(name,root,files):
    path=ROOT/name
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in sorted(set(files)):
            assert f.is_file() and f.resolve().is_relative_to(root)
            assert f.suffix not in deny and f.name not in skip
            z.write(f,f.relative_to(root).as_posix())
    report=dict(file=name,bytes=path.stat().st_size,sha256=sha(path),files=0,archives=1)
    check(path,report)
    report['compiled_circuit_files']=0
    print(report)
    return report
def source():
    direct=['prepare.py','bootstrap.py','fusion_core.py','phase_lift.py','symmetry.py','converter.py','inverse19.py','neon_kernels.py',
            'coupled.py','scalar_events.py','instrumentation.py','source_cache.py','lower_exact.py','post.py','scan.cpp','measure.py',
            'validate.py','meter.py','hoist6.py','structured.py','test_arithmetic.py','check_phase.py','orbits.py','report.py','bundle.py',
            'heads.py','trace_inputs.py','domains.py','audit.py','recheck.py','scope.sh','env.sh','rebuild.sh','gf64_layout.json','tower_terms.json',
            'METHOD.md','REBUILD.md','NOTICE','LICENSE','provenance.json','receipts/fixtures.json','receipts/control.archived.json',
            'receipts/reference.archived.json','receipts/anchor.archived.json','singular.py','receipts/locator_control.json']
    files=[ROOT/f for f in direct]+list((ROOT/'notices').glob('*'))
    for repo in ('manwithacat-voodoo','acceleratorer-vqcc','manwithacat-tools','google-vqcc-compilers'):
        for doc in ('LICENSE','NOTICE'):
            f=REPOS/repo/doc
            if f.is_file():files.append(f)
    files.extend(REPOS/'google-vqcc-compilers/src'/f for f in ('cirq_gf2_tower.py','register_allocator.py'))
    files.extend((REPOS/'manwithacat-tools/scripts').glob('*.py'))
    files.extend(REPOS/'manwithacat-voodoo/vendor/syed-asad-ali-v12'/f for f in ('dqi_source.zip','NOTICE','SOURCE.md'))
    files.extend(SOURCE/f for f in ('NOTICE','LICENSE','CREDITS.md','UPSTREAM.md'))
    files.extend([JET/'source_zip',JET/'frozen_entry.py',JET/'sources.json',KIT/'tools/dqi_public_cut18/kit.json',KIT/'tools/dqi_public_cut18/notebook/retain.py',PAIR/'LICENSE',PAIR/'NOTICE'])
    for folder in ('runs','src','tools/dqi_pair_v12'):
        files.extend(p for p in (KIT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.json','.dat') and p.name not in skip)
    result=pack('source.zip',common,files)
    (ROOT/'receipts/source-audit.json').write_text(json.dumps(result,indent=2))
def evidence():
    direct=['README.md','METHOD.md','REBUILD.md','NOTICE','LICENSE','provenance.json','widths.csv','scores.html','dqi.resources.json','results.json',
            'qualify.log','lowering.log','orbits.log','fusion/generator.log','check_phase.log','check_arithmetic.log',
            'domains.log','meter.log','trace_details.log','structured.log','hoist.log','recheck.log']
    files=[ROOT/f for f in direct]
    for folder in ('receipts','notices','audit'):
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.npz','.txt','.tsv','.json','.md','.csv','.LICENSE','.NOTICE'))
    for folder in ('fusion','fusion/local'):
        files.extend(p for p in (ROOT/folder).glob('*') if p.is_file() and p.suffix in ('.json','.csv','.qed'))
    result=pack('evidence.zip',ROOT,files)
    selected=sorted(set(files+[ROOT/'dqi.kmb',ROOT/'source.zip',ROOT/'evidence.zip']))
    (ROOT/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in selected),encoding='utf-8')
if __name__=='__main__':
    if '--evidence' in sys.argv:evidence()
    else:source()
