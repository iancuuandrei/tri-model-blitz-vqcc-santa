# SPDX-License-Identifier: Apache-2.0
"""Create separate raw and control source archives and a digest manifest."""
from pathlib import Path
import json,zipfile,hashlib,sys
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def checkpath(name):
    p=Path(name)
    assert not p.is_absolute() and '..' not in p.parts
    return p.as_posix()
def emit(dest,members):
    with zipfile.ZipFile(dest,'w') as archive:
        for name,value in sorted(members.items()):
            info=zipfile.ZipInfo(checkpath(name),(2026,12,26,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=(0o100755 if name.endswith('.sh') else 0o100644)<<16
            archive.writestr(info,Path(value).read_bytes())
    with zipfile.ZipFile(dest) as z:
        assert len(z.infolist())==len(members) and z.testzip() is None
        for name,value in members.items():
            assert z.read(checkpath(name))==Path(value).read_bytes()
        assert not any(n.lower().endswith(('.kmb','.kmx','.dll','.so','.exe','.plan')) for n in z.namelist())
    print(dest,len(members),Path(dest).stat().st_size,sha(dest))
def files(names):
    return {f:f for f in names.split()}
def evidence(name,fs):
    return {'evidence/'+Path(f).name:f for f in fs if Path(f).is_file()}
def proof(prefix):
    return [prefix+'.'+f+'.json' for f in ('proof','negative','independent','checked','receipt','Fe76_bliss_A_7381','Fe76_bliss_B_1697','Fe76_bliss_C_4969')]
def run():
    base=files('LICENSE NOTICE AUDIT.md run_wsl.sh admit.py check_receipt.py independent.py neon/src/fast_meet.cc')
    raw=base|files('''README.md fit.py raw.py starts.py regularize.py metrics.py qat.py discrete.py
        canonical.py scale.py rotate.py solve_sos.py train_clean.py replay.ps1 generator.py specialize.py
        emit_fixed.py strict/chem.py strict/emit.py strict/negative.py strict/fast_verify.sh strict/LICENSE
        strict/NOTICE strict/inherited/group.py lineaudit.py gridscan.py gridreport.py additional.py continue3.py''')
    raw['checkpoint/clean.npz']='clean.npz'
    raw.update(evidence('raw',proof('scratch')+'''raw.log starts.log survey_fixed.log qat_fixed.log regularize.log
        continue3.log discrete.log canonical.log scales.log rotate-final.log clean.log rawbase.generator.json
        rawbase-emit.log scratch-emit.log scratch-admit.log official-inputs.json clean.json raw10.json
        disc10c-b10.npz.json disc10c-b10-s.json disc10c-b10-s-gauge.json grid.csv.gz grid.json grid-report.json
        fix9_code-b7.npz.json fix10_code-b7.npz.json l3b_11-b11.npz.json l3c_11-b11.npz.json
        lines.tsv line-hashes.json bound.json training-replay.json replay/train.log additional.log additional-resume.log
        RESULTS.json archive-test/compiler.log archive-test/match.txt'''.split()))
    raw.update(files('scores.html norm_audit.py'))
    if Path('norms.json').exists():raw['evidence/norms.json']='norms.json'
    raw.update(files('compare_replay.py'))
    control=base|files('''replay_control.md replay_control.sh raw.py metrics.py guard.py offset.py rotate.py restore.py norm_audit.py''')
    inp=Path('../chem_astra_break_251m_fullxor/strict-source.zip')
    assert sha(inp)=='e1b3d1a8e8adcc2a1be3b21cc1a105b5afa9f4056da314717dbd58b278d82b24'
    control['strict-source.zip']=inp
    control['evidence/refit.npz']='refit.npz'
    control.update(evidence('control',proof('strict/rebuilt-strict')+'''replay.log control-admit.log guarded.json guard.log margin.json
        metrics.log offset.log rotate2.log restore.log refit.json bound.json norms.json official-inputs.json line-hashes.json lines.tsv'''.split()))
    assert not any('guarded' in name or name.endswith(('.kmb','.plan')) for name in raw)
    emit('source.zip',raw)
    emit('control-source.zip',control)
    names=['source.zip','control-source.zip','scratch.zip','strict/rebuilt-strict.zip','RESULTS.json','AUDIT.md','REPORT.md','scores.html','refit.npz','grid.csv.gz','lines.tsv','training-replay.json']
    Path('SHA256SUMS.txt').write_text(''.join(f'{sha(f)}  {f}\n' for f in names if Path(f).is_file()))
if __name__=='__main__':run()
