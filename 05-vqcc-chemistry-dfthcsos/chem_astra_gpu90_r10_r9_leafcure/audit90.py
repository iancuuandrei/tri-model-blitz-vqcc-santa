# SPDX-License-Identifier: Apache-2.0
"""Serial isolated wave readbacks. No torch in either parent or child."""
from pathlib import Path
import hashlib,json,os,subprocess,sys
from states import digest
ROOT=Path(__file__).resolve().parent
def check(folder,force=False):
    key=folder.relative_to(ROOT).as_posix().replace('/','_')
    path=ROOT/'results'/('diag_'+key+'.json')
    if not path.exists() or force:
        subprocess.run([sys.executable,'-B','continuous90.py',str(folder)],check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1'})
    rec=json.loads(path.read_text())
    assert rec['sha256']==digest(folder/'state.json')
    assert not rec['process']['torch_imported'] and rec['process']['CUDA_VISIBLE_DEVICES']=='-1'
    return rec
def waves(run):
    p=ROOT/'runs'/run
    events=[json.loads(line) for line in (p/'events.jsonl').read_text().splitlines()]
    for j in [240,80,120,160,320]:
        item=next(e for e in events if e['tag']=='checkpoint' and e.get('turn')==1 and e['wave']==j)
        folder=p/f'turn1_{j}'
        assert digest(folder/'state.json')==item['sha256']
        rec=check(folder)
        if j==320:
            archive=json.loads((p/'candidates/SHL320/dfthc_math.json').read_text())
            assert abs(archive['official']['error_2']*1000-rec['e2_mHa'])<1e-8
if __name__=='__main__':
    for run in sys.argv[1:]:
        if (ROOT/'runs'/run/'state.json').exists():check(ROOT/'runs'/run)
        else:waves(run)
    assert 'torch' not in sys.modules

