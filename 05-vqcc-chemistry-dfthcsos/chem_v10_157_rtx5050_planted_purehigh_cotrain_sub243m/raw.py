# SPDX-License-Identifier: Apache-2.0
"""Independent raw-FCIDUMP replay. No cached integral matrices or solver imports."""
import guard157 as guard
guard.pin()
import numpy as np
from dfthcsos.scoreinfra import dfthc_math as dm,reference as ref
from pathlib import Path
import sys,hashlib,json,ctypes as ct,os
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
pins=json.loads(Path('official.json').read_text())
assert sha(ref.PACKAGED_FCIDUMP)==pins['FeMoCo76o113e.fcidump']
assert sha(dm.__file__)==pins['scoreinfra/dfthc_math.py'] and sha(ref.__file__)==pins['scoreinfra/reference.py']
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
raw=ref.load_reference(ref.check_fcidump())
fixed=ref.load_fixed_shifts()
S=dm.symmetric_from_lower(fixed['Hsym_lower'],76).astype(float)
beta=float(fixed['H1_I'].item())-np.trace(S)/2
def replay(path):
    assert path.resolve().is_relative_to(Path.cwd()) and path.parent in (Path('checks'),Path('inputs'),Path('inputs/continuous'),Path('runs/continuous'))
    with np.load(path,allow_pickle=False) as z:
        w=z['W']
        if 'angle_words' in z:
            q=z['angle_words'];ed=z['tree_edges']
            assert q.dtype==np.uint8 and q.max()<128 and q.shape==(76+w.shape[0]*w.shape[1],75)
            assert ed.shape==(75,2) and ed.dtype==np.int64 and w.dtype==np.float64 and int(z['brot'])==7
            assert all(np.array_equal(z[k],fixed[k]) for k in ('Hsym_lower','H1_I'))
            params=ref.load_factorization(path)
            dev=np.max(abs(params['U'].reshape(-1,76)-dm.reconstruct_u_vectors(q[76:].astype(float)/64,ed)))
            assert dev<1.e-13
            checker=dm.evaluate_dfthc_angle_words
            v=checker(q,w,params['H2_I']-w.sum(1),S,beta,raw,brot=7,tree_edges=ed,energy_upper=ref.UPPER_ENERGY)
            kind='angle'
        else:
            u,o=z['U'],z['H2_I']
            X=dm.reconstruct_x(u,w)
            H=dm.build_h1_prime(raw['h1_thc'],S,beta,raw['electrons'],o,X)
            ideal=np.linalg.eigh(H)[1].T
            checker=dm.evaluate_dfthc_vectors
            v=checker(np.vstack((ideal,u.reshape(-1,76))),w,o,S,beta,raw,energy_upper=ref.UPPER_ENERGY)
            kind='continuous'
    passed=bool(kind=='angle' and v['gap_in_domain'] and 3.914898<v['E_gap']<=2*v['Lambda'] and v['Lambda']>49 and max(v['error_1'],v['error_2'])<=.020)
    data=(ct.c_size_t*11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),data,ct.sizeof(data))
    rec=dict(status='VERIFIED',file=path.as_posix(),shape=list(w.shape),sha256=sha(path),kind=kind,checker=checker.__module__+'.'+checker.__name__,pins=pins,metrics=v,chemistry_pass=passed,peak_rss=int(data[1]))
    dst=Path('receipts')/(kind+'_'+path.stem+'.json')
    tmp=dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec,indent=2,allow_nan=False,default=lambda a:a.item())+'\n')
    tmp.replace(dst)
    print(path,passed,v,rec['peak_rss'],flush=True)
for p in sys.argv[1:]:replay(Path(p))
