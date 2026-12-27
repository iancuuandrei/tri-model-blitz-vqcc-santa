# SPDX-License-Identifier: Apache-2.0
"""Sanity checks for native arithmetic, rank evidence and optional cost report."""
import json,csv,math
from pathlib import Path
w=Path(__file__).resolve().parent
def read(n):return json.loads((w/n).read_text())
def rows(n):
    with (w/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
p=read('width_proof.json')
assert len(p['frames'])==33 and all(not x['SAT'] for x in p['frames'])
assert p['negative_control']['SAT']
assert read('leaf_bounds.json')['joint']['lower_bound']==10
assert read('scalar_bounds.json')[0]['lower_bound']==6
g=rows('gauge.csv');assert len(g)==128
assert sum(int(x['difference_T']) for x in g)==3619
j=rows('jet_curve.csv')
assert len(j)==36 and [int(x['weight']) for x in j]==list(range(36))
assert all(int(x['accepted'])==16 for x in j)
assert sum(int(x['base_noninvertible_steps']) for x in j)==544
assert sum(int(x['repeated_padding_singular']) for x in j)==512
assert sum(int(x['field_points']) for x in j)==2358720
assert 'unconstrained_roundtrip=1024' in (w/'jet_audit.txt').read_text(encoding='utf-8-sig')
assert sum(t['tests'] for t in read('batch.json')['rows'])==9216
if (w/'results.json').exists():
    r=read('results.json')
    assert abs(r['excess_return']-19745.1052441406)<1e-8
    assert r['thresholds']['wave3']['888']['static_T']==83708
    assert r['thresholds']['wave2']['888']['static_T']==82788
    assert r['first_zero_error_width_at_285']==851
    assert r['gauge']['log2_upper_probability_70D_at_36000']<-6077
    a=read('untagged.json')
    assert all(t['peak_unguarded_CCX_runs_over_4999'][0]['T']==27720 for t in a.values())
print('All present experiments agree with the reported totals.')