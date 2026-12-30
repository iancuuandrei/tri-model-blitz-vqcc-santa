# SPDX-License-Identifier: Apache-2.0
"""Independent shape arithmetic comparison, archive and seed checks."""
from runtime109 import *
from sub200_atlas import records,expand
from costs_prepare import SpinFreeData_V1
import csv,math
data=json.loads(Path('results.json').read_text())
assert sha('atlas.zip')==data['atlas']['archive_sha256']
assert sha(P/'M.npy')==data['spectrum']['M']
assert sha(P/'context.npz')==data['spectrum']['context']
assert sha('modes.npy')==data['spectrum']['modes']
rng=np.random.default_rng(10891)
count=0
total=0
for z in records():
    total+=len(z)
    for k in rng.choice(len(z),min(len(z),5),replace=False):
        b,r,c,T,p,h=map(int,z[k])
        assert r*c>=300 and 76+r*b<=2048
        m=SpinFreeData_V1(r,b,c,76,10,7)
        o=m.outer_state_prep_qubit_cost()
        a=m.inner_state_prep_qubit_cost()
        assert T==m.outer_state_prep()+m.inner_state_prep()+m.givens_rotations()
        assert p==o['persistent']+a['persistent'] and h==max(o['temporary'],a['temporary'])
        count+=1
assert total==data['atlas']['triples_union']
with open('B47.csv') as f:
    rect=list(csv.DictReader(f))
assert len(rect)==1980
for z in rect:
    lam=float(z['lambda_eff'])
    for target in [200,205,215]:
        p=int(z['ccx'+str(target)])
        scores=[lam*int(z['Q'])*(int(z['T_nl'])+2*(p+d)) for d in [0,1]]
        assert scores[0]<target*1e6<=scores[1]
for z in data['measured'].values():
    for q in z['resources']:
        for target in [200,205,215]:
            f=q['Q']*z['metrics']['lambda_eff']
            p=q['ccx'+str(target)]
            assert f*(q['T_nl']+2*p)<target*1e6<=f*(q['T_nl']+2*p+2)
for z in data['seeds']:
    assert sha(z['file'])==z['sha256']
    assert z['replay']['e1_Ha']<1e-12
    assert abs(z['replay']['E_gap']-3.914912)<1e-9
    assert z['replay']['Lambda']>49
assert len(data['measured'])==11 and len(data['bounds'])==10
assert all(v['peak_RSS']<300000000 for cat in ['fresh','hybrid','tuned'] for v in data[cat].values())
assert data['peak_RSS_bytes']<300000000
assert len(list(Path('seeds_sub200').glob('*.npz')))==4
out=dict(archive_triples=total,official_rechecks=count,B47_boundaries=len(rect)*3,measured_boundaries=11*6*3,
         seed_sha256_checks=4,peak_RSS=peak(),report=sha('REPORT.md'),results=sha('results.json'))
save('audit.json',out)
print(out)
