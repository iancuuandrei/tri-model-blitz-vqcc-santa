# SPDX-License-Identifier: Apache-2.0
"""Raw FCIDUMP numerical replay on Colab. No circuit execution."""
from common import ROOT,sha,ref,dm,np,json,sys,Path,save,math
from dfthcsos.scoreinfra import costs_prepare as cp
def resource(shape,eff,bits=7):
    r,b,c=shape
    g=cp.SpinFreeData_V1(N=76,R=r,B=b,C=c,chi=10,beta=bits)
    p=[g.outer_state_prep_qubit_cost(),g.inner_state_prep_qubit_cost()]
    Q=5*bits+sum(int(x['persistent']) for x in p)+max(128-5*bits-(75+r*b).bit_length(),*(int(x['temporary']) for x in p))
    T=int(g.outer_state_prep()+g.inner_state_prep()+g.givens_rotations())
    return dict(Q=Q,T_nl=T,J=5,assumed_max_width=128,
                max_pass_ccx={str(n):math.ceil(.5*(n*1e6/eff/Q-T))-1 for n in (195,200,218,230,232,238)} if math.isfinite(eff) and eff>0 else {})
def run(files):
    pins=json.loads((ROOT/'raw_replay.json').read_text())
    for key,path in dict(FCIDUMP=ref.PACKAGED_FCIDUMP,shifts=ref.PACKAGED_FIXED_SHIFTS,checker=dm.__file__,parser=ref.__file__,costs=cp.__file__).items():
        assert sha(path)==pins['inputs'][key],key
    raw=ref.load_reference(ref.check_fcidump())
    f=ref.load_fixed_shifts()
    s=dm.symmetric_from_lower(f['Hsym_lower'],76).astype(float)
    beta=float(f['H1_I'].item())-.5*np.trace(s)
    for path in files:
        path=Path(path)
        with np.load(path,allow_pickle=False) as z:
            w=z['W'];bits=int(z['brot'])
            m=dm.evaluate_dfthc_angle_words(z['angle_words'],w,z['H2_I']-w.sum(1),s,beta,raw,
                brot=bits,tree_edges=z['tree_edges'],energy_upper=ref.UPPER_ENERGY)
        passed=bool(m['gap_in_domain'] and max(m['error_1'],m['error_2'])<=.020 and m['Lambda']>49 and m['E_gap']>3.914898)
        digest=sha(path)
        for row in pins['checks']:
            if row['sha256']==digest:
                assert passed and all(abs(m[k]-v)<1e-7 for k,v in row['official'].items())
        report=dict(path=str(path),sha256=digest,chemistry_pass=passed,
            metrics={k:(float(v) if math.isfinite(v) else None) for k,v in m.items()},
            resources=resource(w.shape,m['lambda_eff'],bits))
        print(json.dumps(report),flush=True)
        if path.parent!=ROOT/'checks':save(path.with_suffix('.raw.json'),report)
if __name__=='__main__':run(sys.argv[1:] or sorted((ROOT/'checks').glob('15_95_29_*.npz')))

