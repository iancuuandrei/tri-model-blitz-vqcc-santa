# SPDX-License-Identifier: Apache-2.0
"""Wave 11. Independent official chemistry only, no circuit simulation or score."""
import os,sys,resource,hashlib,json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra import reference as ref,dfthc_math as chem
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def audit(dest,names):
    root=Path(ref.__file__).resolve().parents[3]
    assert set(os.sched_getaffinity(0))=={0,1}
    vm=resource.getrlimit(resource.RLIMIT_AS)[0]
    assert 0<vm<=4*1024**3
    meta={'affinity':sorted(os.sched_getaffinity(0)),'vm_limit_bytes':vm,'scores':False,'files':{}}
    def hashes():
        values={}
        for line in Path(__file__).with_name('official.sha256').read_text().splitlines():
            h,f=line.split();values[f]=digest(root/f)
            assert values[f]==h,(f,values[f])
        return values
    meta['official']=hashes()
    shifts=ref.load_fixed_shifts()
    S=chem.symmetric_from_lower(shifts['Hsym_lower'],76).astype(float)
    beta=float(shifts['H1_I'])-.5*np.trace(S)
    source=ref.load_reference(ref.check_fcidump())
    for name in names:
        assert name.isascii() and name.replace('-','').replace('_','').isalnum()
        p=Path(name+'.npz')
        z=np.load(p,allow_pickle=False)
        for k,v in shifts.items():assert np.array_equal(v,z[k])
        W=z['W'];O=z['H2_I']-W.sum(1)
        E=z['tree_edges'];q=z['angle_words']
        assert z['brot']==7 and q.dtype.kind in 'iu' and q.min()>=0 and q.max()<=127
        U=chem.reconstruct_u_vectors(q/64,E)
        assert np.max(abs(U[76:].reshape(z['U'].shape)-z['U']))<1e-13
        result=chem.evaluate_dfthc_angle_words(q,W,O,S,beta,source,brot=7,tree_edges=E,energy_upper=ref.UPPER_ENERGY)
        passed=bool(result['error_1']<.02 and result['error_2']<.02 and result['E_gap']>3.914898 and result['Lambda']>49 and result['gap_in_domain'])
        shape=W.shape
        eligible=bool((shape[0] in range(9,16) and shape[1]<=127 and shape[2] in range(28,46)) or shape==(9,159,48))
        model=SpinFreeData_V1(*shape,76,10,7)
        a,c=model.outer_state_prep_qubit_cost(),model.inner_state_prep_qubit_cost()
        Q={j:int(a['persistent']+c['persistent']+j*7+max(a['temporary'],c['temporary'],128-(len(q)-1).bit_length()-j*7)) for j in (5,6,7)}
        T=int(model.outer_state_prep()+model.inner_state_prep()+model.givens_rotations())
        entry=dict(shape=shape,in_scope=eligible,chemistry_pass=passed,eligible_to_compile=eligible and passed,sha256=digest(p),Q128=Q,T_heur=T,**result)
        print(name,entry,flush=True)
        meta['files'][name]=entry
        z.close()
    assert meta['official']==hashes()
    meta['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert 0<meta['peak_RSS_KiB']<4194304
    Path(dest+'.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':audit(sys.argv[1],sys.argv[2:])
