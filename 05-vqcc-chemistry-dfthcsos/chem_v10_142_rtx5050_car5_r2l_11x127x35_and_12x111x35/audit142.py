# SPDX-License-Identifier: Apache-2.0
"""Reopen all wave outputs with #140's detector and cross-check provenance."""
import guard140 as guard
guard.setup_apache_paths()
from t_hyperplane_140 import detect_invariant_controls,contract_general
from guard140 import WORK_DIR as root,sha256_file as sha
from pathlib import Path
import numpy as np,json
import math142
def read(n):
    with np.load(root/'exports'/(n+'.npz'),allow_pickle=False) as z:
        return z['angle_words'],z['tree_edges'],tuple(z['W'].shape)
def load(p):return json.loads(Path(p).read_text())
ledger=load('results.json')
results={};starts={}
for s in ledger['prep']:
    q,e,shape=read(s+'_prep')
    controls=[len(detect_invariant_controls(q[:,5*j-5:5*j],q[:,5*j:5*j+5])['planted_high_masks']) for j in range(1,15)]
    assert controls==[5]*14
    starts[s]=controls
for key,r in ledger['waves'].items():
    assert sha(root/'exports'/(r['source']+'.npz'))==r['source_sha']
    q,e,shape=read(key)
    old,te,sh=read(r['source'])
    assert np.array_equal(e,te) and shape==sh
    car=np.tile(math142.make_car5_rows(len(q)),(1,15))
    assert np.array_equal(((q>>5)^(q>>6))&1,car)
    prior=ledger['waves'].get(r['source'],{}).get('layout',{})
    if r['source'].endswith('_reorder'):
        event=next(d for d in ledger['events'] if d['kind']=='permutation' and d['tag']==r['source'])
        prior=ledger['waves'][event['source']]['layout']
        prev,pt,_=read(event['source'])
        for j in map(int,prior):
            sl=slice(5*j-5,5*j+5)
            assert np.array_equal(old[:,sl],prev[:,sl]) and np.array_equal(te[sl],pt[sl])
    limits={}
    for k,spec in r['layout'].items():
        j=int(k)
        left,right=q[:,5*j-5:5*j],q[:,5*j:5*j+5]
        obj=contract_general(left^right)
        m,L=len(obj[1]),len(obj[4])
        assert m==r['rank'][j] and m<=spec[1] and L<=spec[2]
        limits[k]=[m,L]
        if k in prior:
            assert np.array_equal(q[:,5*j-5:5*j+5],old[:,5*j-5:5*j+5])
    assert set(prior)<=set(r['layout'])
    results[key]=dict(prior=list(prior),measured=limits,car5=True,prior_unchanged=True,raw_pass=ledger['raw'][key]['chemistry_pass'])
for key in ledger['verified']:
    row=ledger['waves'][key]
    assert row['projection']['score']==min(d['projection']['score'] for d in ledger['waves'].values() if d['best']['passed'] and d['projection']['ccx'][0]==row['projection']['ccx'][0])
    x=ledger['verified'][key]
    budget=.5*(ledger['comparison']['134']/x['lambda_eff']/x['num_qubits']-x['resources']['heuristic_toffoli'])
    print(key,'threshold',budget,'CCX needed',x['resources']['angles_toffoli_per_pass']-budget)
    rec=ledger['manifests'][key]['records']
    assert len(rec)==15 and sum(r['verify']['mutations_rejected'] for r in rec)==166
    assert all(r['verify']['shots_per_addr_per_dir']==64 for r in rec)
    assert all(r['structure']['n_planted_high']==5 for r in rec[1:])
assert len(ledger['raw'])==len(list((root/'exports').glob('*.npz')))+2
print(len(results),sum(d['raw_pass'] for d in results.values()),'passes')
guard.safe_dump_json(root/'receipts'/'audit142.json',dict(prep=starts,waves=results,peak_rss=guard.peak_rss_bytes()))

