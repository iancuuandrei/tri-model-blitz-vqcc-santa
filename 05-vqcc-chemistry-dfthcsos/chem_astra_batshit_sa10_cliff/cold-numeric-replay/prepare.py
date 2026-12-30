# SPDX-License-Identifier: Apache-2.0
"""Cache official parser output for repeated local calls. No surrogate references."""
from raw import *
import json
def prepare():
    path=ref.check_fcidump()
    r=ref.load_reference(path)
    fixed=ref.load_fixed_shifts()
    print('loaded',r['ecore'],r['oei'].shape,r['tei'].shape,flush=True)
    s=math.symmetric_from_lower(fixed['Hsym_lower'],n).astype(float)
    beta=float(fixed['H1_I'].item())-np.trace(s)*.5
    with np.load('reference.npz') as f:
        assert np.array_equal(f['a'],r['h1_thc']-56.5*s+beta*np.eye(n))
        assert np.array_equal(f['v'],pack(r['tei'][i,j])*fac[:,None]+.5*(np.outer(pack(s),pack(np.eye(n)))+np.outer(pack(np.eye(n)),pack(s))))
    np.save('official_tei.npy',r.pop('tei'))
    np.savez('official_small.npz',**r)
    sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[path,OFF/'FeMoCo76o113e.fixed_shifts.npz',OFF/'verify.py',OFF/'scoreinfra/dfthc_math.py',OFF/'scoreinfra/costs_prepare.py',OFF/'scoreinfra/reference.py','official_tei.npy','official_small.npz','reference.npz']
    Path('inputs.json').write_text(json.dumps({Path(p).name:sha(p) for p in files},indent=2)+'\n')
def load():
    s=ref.load_fixed_shifts()
    S=math.symmetric_from_lower(s['Hsym_lower'],n).astype(float)
    beta=float(s['H1_I'].item())-np.trace(S)*.5
    ref.check_fcidump()
    r=dict(np.load('official_small.npz'))
    r.update(tei=np.load('official_tei.npy',mmap_mode='r'),ecore=float(r['ecore']),electrons=int(r['electrons']),orbitals=int(r['orbitals']))
    return r,S,beta
if __name__=='__main__':prepare()

