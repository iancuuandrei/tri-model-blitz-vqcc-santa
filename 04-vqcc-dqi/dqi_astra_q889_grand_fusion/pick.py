# SPDX-License-Identifier: Apache-2.0
"""Select only fully screened source builds, preferring a stable zero-error default."""
from pathlib import Path
import json,shutil,sys,subprocess
from prepare import sha
root=Path(__file__).resolve().parent
candidates={'fusion59':'fusion/width_merged/q889.kmb','measured':'fusion/width_final/q889.kmb'}
def read(path):return json.loads(path.read_text())
def select(verify=False):
    ranking=[]
    for name,file in candidates.items():
        d=root/'receipts'/name
        control=read(d/'engine-0.json')
        assert control['verified_shots']==102400
        if control['status']!='PASS' or control['value_errors']+control['phase_errors']:
            print('Excluded by zero-error default',name,flush=True)
            continue
        r=read(d/'sweep.json')
        assert r['sha256']==control['circuit_sha256']==sha(root/file)
        assert r['shots']==307200 and r['salts']==['','fusion-proof-A','fusion-proof-B']
        ranking.append(dict(name=name,file=file,default=control['score'],mean=r['mean_cost'],errors=r['errors'],digest=r['sha256']))
    assert ranking,'No qualified member'
    ranking.sort(key=lambda c:(c['mean'],c['default']))
    best=ranking[0]
    dest=root/'receipts'/best['name']
    official=dest/'official-0.json'
    if not official.exists() and verify:
        subprocess.run([sys.executable,'-B',str(root/'validate.py'),'official',str(root/best['file']),str(dest),'--threads','3','--draws','0'],check=True)
    rep=read(official)
    assert rep['status']=='PASS' and rep['verified_shots']==102400 and not (rep['value_errors'] or rep['phase_errors'])
    assert rep['circuit_sha256']==best['digest'] and rep['score']==best['default']
    out=root/'dqi.kmb'
    if out.exists():
        assert sha(out)==best['digest'],'Use a fresh extraction. Refusing to replace another circuit.'
    else:
        shutil.copyfile(root/best['file'],out)
        assert sha(out)==best['digest']
    rec=dict(rule='Require a zero-failure default, then minimize the mean of three predeclared full Rust draws. Require the unmodified official default to agree.',ranked=ranking,selected=best)
    (root/'selection.json').write_text(json.dumps(rec,indent=2))
    print(json.dumps(rec,indent=2))
    return rec
if __name__=='__main__':select('--verify-if-needed' in sys.argv)
