# SPDX-License-Identifier: Apache-2.0
"""Consolidate receipts. Never score a failed family."""
from pathlib import Path
import numpy as np,json,hashlib
from audit import audit,get,sha
from recode import ranks
from chem import problem
def run():
    names=['control','signed_control','h69']
    audit(names)
    report=get('audit.json')
    report['shapes']=get('neighbors.json')
    assert {tuple(row['shape']) for row in report['shapes']}=={(8,127,c) for c in range(52,57)}|{(7,127,62)}
    numeric=get('round54.numeric.json')
    family=report['families']['h69']
    with np.load('h69/submission.npz') as data,np.load('round54_codes.npz') as z:
        words=data['angle_words'];addresses=np.arange(len(words))
        assert np.all((z['res']<0)|(words%z['mod']==z['res']))
        delta=words.reshape(-1,15,5).copy()
        delta[:,1:]^=delta[:,:-1]
        masks=np.zeros(15,dtype=np.int64)
        for (j,k,mask),g,h in zip(z['code_keys'],z['code_g'],z['code_h']):
            select=np.flatnonzero([mask>>l&1 for l in range(5)])
            bit=np.bitwise_xor.reduce((delta[:,k,select]>>j)&1,axis=1)
            assert np.array_equal(bit,g[addresses&15]^h[addresses>>4])
            masks[k]+=1
        assert masks.sum()==120 and np.array_equal(30-masks,ranks(words))
        assert np.array_equal(data['tree_edges'],z['edges'])
        numeric['verified_relation_counts']=masks.tolist()
        numeric['sensitivity_fractions']=z['shares'].tolist()
    report['h69']=numeric
    numeric['static_toffoli']=numeric['charges']['toffoli']+2*family['ccx_per_pass']
    numeric['conditional_cost_at_46_865']=46.865*numeric['qubits']*numeric['static_toffoli']
    numeric['pass_limits_at_46_865']={str(gate):int((gate/(numeric['qubits']*46.865)-numeric['charges']['toffoli'])//2)
        for gate in (251510000,243995920,233000000,230000000)}
    eig=np.linalg.eigvalsh(problem()['G'])
    f50,f54=[1000*float(np.linalg.norm(eig[:-8*c])) for c in (50,54)]
    report['spectral_check']={'C50_mHa':f50,'C54_mHa':f54,'squared_floor_reduction_mHa2':f50**2-f54**2}
    print('spectrum',report['spectral_check'])
    for name in names:
        family=report['families'][name]
        first=family['salts'][0]
        if first['status']=='PASS':
            row=get(name+'.'+(first['salt'] or 'default')+'.json')
            family['metrics']=row['metrics']
            family['shots_per_salt']=row['verified_shots']
            family['T']=row['toffoli_count'];family['Q']=row['num_qubits']
    report['best_verified']=min((name for name in names if report['families'][name]['salts'][0]['status']=='PASS'),
      key=lambda name:report['families'][name]['salts'][0]['score'])
    report['sha256_sources']={str(p):sha(p) for subseq in ('*.py','*.sh','upstream/*.py','build/*.cc','build/*.h') for p in Path('.').glob(subseq)}
    report['plan_sha256']={str(p):sha(p) for pattern in ('heavy_plans/*.plan','gauge1/*.plan','ctrlquick/*.plan')
        for p in Path('.').glob(pattern)}
    Path('RESULTS.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['best_verified'],report['h69']['static_toffoli'],report['h69']['conditional_cost_at_46_865'])
if __name__=='__main__':run()
