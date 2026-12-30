# SPDX-License-Identifier: Apache-2.0
"""Copy only named code and licence files, never upstream arrays or built libraries."""
from pathlib import Path
import json,shutil,hashlib
X=Path(__file__).resolve().parent
A=X.parent/'chem_astra_gpu90_r10_r9_leafcure'
B=X.parent/'chem_astra_gpu98_227k_sub256m_and_r9_gamma0'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
pins={A:'81c4e6b3e28b0bfbf538862ce44dfe462ff746d3991193ed584078ad99d7adda', B:'dd4431cec652730626632756acb030d6697ce77548637d1572ce09b5869a116f'}
def index(d):
    m=d/'SHA256SUMS.txt'
    assert sha(m)==pins[d]
    return {f:h for h,f in (s.split('  ',1) for s in m.read_text().splitlines())}
def copy(d,files):
    idx=index(d)
    f=X/'import101.json'
    r=json.loads(f.read_text()) if f.exists() else {}
    for name in files:
        assert Path(name).name==name and sha(d/name)==idx[name]
        if name in r:
            assert r[name]['sha256']==idx[name];continue
        assert not (X/name).exists(),name
        shutil.copyfile(d/name,X/name)
        assert sha(X/name)==idx[name]
        r[name]=dict(source=d.name,manifest=pins[d],sha256=idx[name])
    f.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':
    copy(B,'LICENSE NOTICE NOTICE83 NOTICE89 NOTICE92 NOTICE93 env94.ps1 working_set.py receipt92.py evaluate95.py fcicache90.py readback.py physics.py costs90.py states.py device92.py apex.py geometry.py guided94.py'.split())
    copy(A,['trees.py','tree90.py'])
