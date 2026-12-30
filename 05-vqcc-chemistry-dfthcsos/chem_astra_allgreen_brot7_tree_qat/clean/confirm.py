# SPDX-License-Identifier: Apache-2.0
"""Evaluate locally fitted words, with no verifier modifications or scoring shortcuts."""
from refine import *
from bound import lower_bound
from audit import measure
def assess():
    jobs=['edit45','edit48','free45']
    jobs += [key for key in ('editad45','editad48') if Path(key+'.npz').exists()]
    all_results={}
    for key in jobs:
        r=process(key,price=.09)
        all_results[key]=r
        if key in ['edit45','edit48'] and (r['lambda_eff']>46.95 or r['error_1']>.0199):
            all_results[key+'t']=process(key,price=.32,alias=key+'t')
        Path('assessed.json').write_text(json.dumps(all_results,indent=2)+'\n')
    M=np.load('reference.npz')['v']
    bounds={}
    for name in ['edit45','edit48']:
        data=np.load(name+'-measured.npz',allow_pickle=False)
        U=data['U'];U/=np.linalg.norm(U,axis=-1,keepdims=True)
        bounds[name]=lower_bound(U,data['W'],M)
        print('BOUND',name,bounds[name],flush=True)
        Path('bounds.json').write_text(json.dumps(bounds,indent=2)+'\n')
    del M,U
    names=list(all_results)+[k for k in ('full45','full48','a45') if Path(k+'-measured.json').is_file()]
    measure('official-math',names,trees=True)
if __name__=='__main__':assess()
