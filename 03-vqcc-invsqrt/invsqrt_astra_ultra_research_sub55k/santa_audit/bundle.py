# SPDX-License-Identifier: Apache-2.0
"""Package the review code and supplied lab, no programs or historical A-derived tables."""
import os,sys,zipfile,subprocess
from pathlib import Path
from budget import sha,check_rss
S=Path(__file__).resolve().parent
def run():
    output=S/'Santa_Audit_Repro.zip'
    path=S.parent/'work'/'santa_clean_replay'
    assert not path.exists()
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as w:
        for f in sorted([p for p in S.glob('*.py') if p.name!='bundle.py']+list((S/'lab').glob('*'))+[S/'inputs.sha256']):
            assert f.suffix in ('.md','.py','.csv','.sha256')
            o=zipfile.ZipInfo(f.relative_to(S).as_posix(),(2026,12,27,12,0,0))
            o.compress_type=zipfile.ZIP_DEFLATED;w.writestr(o,f.read_bytes())
    print(sha(output),flush=True)
    with zipfile.ZipFile(output) as w:
        assert w.testzip() is None
        w.extractall(path)
    p=subprocess.run([sys.executable,'-B',str(path/'run.py')],cwd=path,capture_output=True,encoding='utf-8',errors='replace')
    (S/'clean_replay.log').write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
    assert not p.returncode,p.stderr[-800:]
    verify=('individual_metrics.csv','control_pairs.csv','pilot_pinned_B.csv','root_survival.csv','replay/pilot_B_regenerated.csv')
    for f in verify:assert (S/f).read_bytes()==(path/f).read_bytes(),f
    import json
    for f in ('audit.json','negative_controls.json','source_checks.json','retrospective.json','toy_certificate.json'):
        def rd(p):
            x=json.loads((p/f).read_text(encoding='utf-8'))
            for tag in ('peak','peak_bytes','seconds'):x.pop(tag,None)
            return x
        assert rd(S)==rd(path),f
    print('PASS bytewise CSV, logical JSON and negative controls',check_rss())
if __name__=='__main__':run()
