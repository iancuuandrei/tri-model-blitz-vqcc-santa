# SPDX-License-Identifier: Apache-2.0
"""Independent full-tensor numerical check of the stored words. Does not simulate or score."""
from pathlib import Path
import numpy as np,sys,json
from chem import N,problem,i,j,scale
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'data/official/verifiers'))
from dfthcsos.scoreinfra import reference as R, dfthc_math as M
def run():
    target=R.load_reference(R.check_fcidump())
    p=R.load_fixed_shifts()
    S=M.symmetric_from_lower(p['Hsym_lower'],N).astype(np.float64)
    beta=float(p['H1_I'])-.5*np.trace(S)
    h=target['h1_thc']-target['electrons']*.5*S+np.eye(N)*beta
    const=R.UPPER_ENERGY-target['ecore']+target['electrons']*beta
    m=target['tei'][i[:,None],j[:,None],i,j];shift=np.outer(S[i,j],i==j)
    G=(m+.5*(shift+shift.T))*scale*scale[:,None]
    differences={k:float(np.linalg.norm(d-problem()[k])) for k,d in [('G',G),('h',h),('const',const)]}
    assert max(differences.values())<1.e-12
    print('cache differences',differences,flush=True)
    records={'cache_differences':differences,'source':'Packaged FCIDUMP and dfthcsos.scoreinfra.dfthc_math, stored words'}
    for name in ('h69','signed_control','control'):
        d=np.load(Path(name)/'submission.npz')
        words=d['angle_words'];w=d['W']
        metrics=M.evaluate_dfthc_angle_words(words,w,d['H2_I']-w.sum(1),S,beta,target,brot=7,tree_edges=d['tree_edges'],energy_upper=R.UPPER_ENERGY)
        report=Path('round54.numeric.json') if name=='h69' else Path(name+'.default.json')
        other=json.loads(report.read_text())['metrics']
        assert all(abs(metrics[k]-other[k])<2.e-10 for k in ('error_1','error_2','E_gap','lambda_eff','Lambda'))
        records[name]=metrics
        print(name,metrics,flush=True)
    Path('crosscheck.json').write_text(json.dumps(records,indent=2,default=float))
if __name__=='__main__':run()
