"""Audit the receipt, regenerate degree witnesses from the packed tables
and run a hybrid smoke test. --full replays all legal inputs.
"""
from pathlib import Path
import sys,hashlib,json
import numpy as np
from certificate import prove
from tables import Predicates,ROOT,read,run_anchor
from extend import anf_inplace,combinations
from forms import obstruction
from screen import N

def verify(full=False):
    base=ROOT.parent/'chair/fusion36'
    receipt=read(base/'official_default.json')
    stages=read(base/'output/stages.json')
    sha=hashlib.sha256((base/'output/invsqrt.kmb').read_bytes()).hexdigest()
    assert receipt['status']=='PASS' and sha==receipt['circuit_sha256']==stages['kmb_sha256']
    assert stages['expected_toffolis']==sum(a['expected']for a in stages['stages'])==1422
    assert abs(stages['expected_score']-36*(1422+stages['rotation_equivalents']+.25))<1e-8
    print('control',sha,receipt['score'],flush=True)
    preds=Predicates()
    tab=read(ROOT/'tables.json')
    assert preds.sha==tab['controllers_sha256']
    for name in ('anchor','direct','check_mid'):
        row=read(ROOT/(name+'.json'))
        for key in ('phase_sha256','observables_sha256','inputs','min_slack','cost','angles'):
            assert tab[key]==row[key],(name,key)
    ext=read(ROOT/'extension3.json')
    assert ext['code_sha256']==tab['code_sha256']
    assert ext['inverse_errors']==ext['quotient_errors']==0
    forms=read(ROOT/'forms.json')
    for item,proof in zip(ext['tables'],forms['rows'],strict=True):
        j=item['j']
        a=np.unpackbits(preds.data[j],bitorder='little')
        anf_inplace(a)
        d=item['degree_at_most']
        for k in range(23-d):
            for group in combinations(range(23),k):
                assert a[a.size-1-sum(1<<i for i in group)]==0
        assert a[a.size-1-item['top_witness_excluded_mask']]==1
        assert int(a.sum())==item['anf_weight']
        assert dict(j=j,**obstruction(a,d))==proof
    assert prove()==read(ROOT/'certificate.json')
    assert 2*sum(row['one_way'] for row in forms['rows'])==forms['clean_separate_lower']==640
    print('16 Boolean tables verified',preds.sha,flush=True)
    test=run_anchor(N if full else 8192,direct=True,controller=preds)
    for k in ('limit','ledger','angles','cost','data_failures','phase_failures'):
        assert json.loads(json.dumps(test[k]))==tab[k],k
    assert tab['inputs']==N and abs(58000/36-tab['cost']-tab['angles']-tab['limit'])<1e-10
    assert tab['min_slack']==read(ROOT/'mid.json')['min_slack']
    if full:
        assert all(tab[k]==v for k,v in test.items() if k!='ledger')
    print('hybrid',test['inputs'],'passed, strict budget',test['limit'],flush=True)
if __name__=='__main__':verify('--full' in sys.argv)
