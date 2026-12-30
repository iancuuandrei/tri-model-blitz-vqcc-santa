# SPDX-License-Identifier: Apache-2.0
from start import *
from raw156 import raw_check
from dfthcsos.scoreinfra import dfthc_math as dm,reference as ref
from dfthcsos.verify import native_inputs
_,_,S,beta=native_inputs(dict(np.load('chem/base_11_127_37.npz')))
data=ref.load_reference(ref.check_fcidump())
rec={}
for k in (1024,512):
    name=f'cont_{k}_12_111_33_2'
    z=np.load('chem/'+name+'.npz');expected=json.loads(Path('chem/'+name+'.json').read_text())['metrics']
    d,W=z['D'],z['W']
    for mode,H1 in [('tied',d[z['H']]),('decoupled',z['H1_free'])]:
        u=np.vstack((H1,d[z['ix'].ravel()]))
        r=dm.evaluate_dfthc_vectors(u,W,z['H2_I']-W.sum(1),S,beta,data,energy_upper=ref.UPPER_ENERGY)
        print(k,mode,r,cap(),flush=True)
        assert abs(1000*r['error_2']-expected['e_c'])<1e-7
        assert abs(1000*r['error_1']-expected['e1_'+mode+'_mHa'])<1e-7
        assert abs(r['lambda_eff']-expected['lambda_eff'])<1e-7
        rec[name+'_'+mode]=r
        g.safe_dump_json('continuous_raw.json',rec)

