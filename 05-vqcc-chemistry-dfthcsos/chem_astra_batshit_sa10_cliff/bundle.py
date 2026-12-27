# SPDX-License-Identifier: Apache-2.0
"""Reproducible chemistry-only research package. Whitelist all sources and outputs."""
import hashlib,sys,json,zipfile
from pathlib import Path
from check_release import sha,load
def bundle():
    pick=load('selection.json')
    folder=pick['folder'];src=pick['npz']
    required="""LICENSE NOTICE NOTICE.upstream strict/NOTICE strict/fast_verify.sh strict/emit_ref.py strict/chem.py
        README.md METHOD.md fit-errors.html add_evidence.py replay_test.py replay_evidence.json cold.ps1 method_body.md make_method.py selection.json select_release.py canonical.py ten.py RESULTS.json inputs.json environment.json
        raw.py fit.py launch.py metrics.py cone.py prepare.py solve_sos.py wide_diagnostics.py promote.py
        selected.py retrain.py research.py tangent.py screen.py allchecks.py grid.py bounds.py witness.py ranked.py
        wider.py qat.py discrete.py sweep.py joint.py roundwide.py toptrain.py lower.py
        algebra.py planes.py compile10.py make_emitter.py fast_meet.cc ws.sh regenerate.sh admit.py
        independent.py check_release.py summary.py bundle.py
        ranking.json top.json prior_grid_check.json witness.json bounds.json requested.csv highlight.csv
        best.proof.json best.independent.json best.receipt.json official-inputs.json""".split()
    required=[folder+p[4:] if p.startswith('best.') else p for p in required]
    required+=[folder+'.'+a+'.json' for a in load(folder+'.receipt.json')['salts']]
    required+=sorted(str(p).replace(chr(92),'/') for p in Path('grid').glob('unique_*.csv'))
    if Path(folder+'.supplement.json').is_file():required.append(folder+'.supplement.json')
    if Path('cold_evidence.json').is_file():required.append('cold_evidence.json')
    required+=['control12/best.sa10_winter_A_389197.json','clean11run.proof.json','clean11run.independent.json','control12/best.proof.json','control12/best.independent.json']
    entries={p:p for p in required}
    if Path('cold-numeric-replay/train.log').is_file():entries['evidence/cold-train.log']='cold-numeric-replay/train.log'
    for path in (src,str(Path(src).with_suffix('.screen.json'))):
        entries['checkpoint/'+path]=path
    for name in ('launch.log','deeper.log','cone.log','joint.log','qat.log','finaltop.log','toptrain.log','topfinish.log','tangent.log','refine.log','lower_retry.log','build.log','official.log','proof.log','ten.log','canonical.log','c11build.log','c11proof.log','tenbuild.log','tenproof.log','finalverify.log'):
        if Path(name).exists():entries['evidence/'+name]=name
    assert all(Path(path).is_file() for path in entries.values())
    def member(k):
        e=zipfile.ZipInfo(k,(2026,12,26,0,0,0));e.compress_type=zipfile.ZIP_DEFLATED
        e.external_attr=(0o100755 if k.endswith('.sh') else 0o100644)<<16
        return e
    manifest={k:sha(path) for k,path in sorted(entries.items())}
    with zipfile.ZipFile('source.zip','w') as z:
        for k,path in sorted(entries.items()):z.writestr(member(k),Path(path).read_bytes())
        z.writestr(member('MANIFEST.sha256'),''.join(h+'  '+k+'\n' for k,h in manifest.items()))
    with zipfile.ZipFile('source.zip') as z:
        assert z.testzip() is None
        for k,h in manifest.items():assert hashlib.sha256(z.read(k)).hexdigest()==h
        for k in z.namelist():
            assert not k.endswith(('.kmb','.plan','.dll','.so','.fcidump'))
            if k.endswith('.py'):compile(z.read(k),k,'exec')
    Path('SHA256SUMS.txt').write_text(''.join(sha(k)+'  '+k+'\n' for k in ('best.zip','source.zip','METHOD.md','RESULTS.json','top.json',src)))
    print('source members',len(entries)+1)
    print(Path('SHA256SUMS.txt').read_text())
if __name__=='__main__':bundle()







