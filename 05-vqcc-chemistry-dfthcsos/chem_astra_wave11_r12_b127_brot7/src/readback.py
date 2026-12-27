# SPDX-License-Identifier: Apache-2.0
"""Run the original chemistry functions before admitting a table to compilation."""
from raw import *
import json
from dual import makeY
from evaluate import metrics
from refine import correct,tilted_offset
def readback(dst,jobs):
    shifts=ref.load_fixed_shifts()
    S=math.symmetric_from_lower(shifts['Hsym_lower'],76).astype(float)
    beta=float(shifts['H1_I'])-.5*np.trace(S)
    source=ref.load_reference(ref.check_fcidump())
    f=np.load('reference.npz')
    M,A,G=f['v'],f['a'],float(f['g0'])
    D=pack(np.load('density.npy'))
    reports={}
    for job in jobs:
        path=Path(job+'.npz')
        z=np.load(path,allow_pickle=False)
        W=z['W']
        if 'angle_words' in z:
            O=z['H2_I']-W.sum(1)
            b=int(z['brot'])
            E=z['tree_edges'];q=z['angle_words']
            rows=math.reconstruct_u_vectors(q/(1<<(b-1)),E)
            assert np.max(abs(rows[n:].reshape(z['U'].shape)-z['U']))<1e-13
            U=z['U'];V=rows[:n]
            r=math.evaluate_dfthc_angle_words(q,W,O,S,beta,source,brot=b,tree_edges=E,energy_upper=ref.UPPER_ENERGY)
        else:
            U=z['V'];b=None
            Y=makeY(U,W)
            if 'O' in z:O=z['O'];H=A-unpack(O.ravel()@Y)
            else:W,O,H=correct(W,tilted_offset(A,Y,D,.31,110),A,Y,G)
            V=np.linalg.eigh(H)[1].T
            rows=np.concatenate([V,U.reshape(-1,n)])
            r=math.evaluate_dfthc_vectors(rows,W,O,S,beta,source,energy_upper=ref.UPPER_ENERGY)
        Y=makeY(U,W);H=A-unpack(O.ravel()@Y)
        p=metrics(H,G,W,O,V,np.linalg.norm(Y.T@Y-M))
        delta=max(abs(p[k]-r[k]) for k in ('error_1','error_2','E_gap','Lambda','lambda_eff'))
        assert delta<1e-8
        gate=bool(max(r['error_1'],r['error_2'])<.02 and r['Lambda']>49 and r['E_gap']>3.914898 and r['gap_in_domain'])
        reports[job]=dict(brot=b,shape=W.shape,packed_max_abs_difference=delta,strict_metrics=gate,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**r)
        print(job,reports[job],flush=True)
        Path(dst+'.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':readback(sys.argv[1],sys.argv[2:])
