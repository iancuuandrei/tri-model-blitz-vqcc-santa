# SPDX-License-Identifier: Apache-2.0
"""Expand the traced 33 identical closing bodies and 32 phase sites into a site inventory."""
import json,csv
from pathlib import Path
here=Path(__file__).parent.resolve()
st=here/'stack'
def read(p):return json.loads(p.read_text())
meta=read(st/'wires.json')
assert sum(meta['closing_census'].values())==33
stats=read(st/'fusion_counts.json')
assert (stats['affine'],stats['no_next_1'],stats['no_next_2'],stats['no_next_3'])==(15,8,1,8)
assert stats['stream220']==32 and stats['phase78']==15
stage={s['stage']:s['static_T'] for s in read(st/'full.resources.json')['stages']}
mapping=read(st/'placement.json')['order']
out=here/'receipts/accounting'
out.mkdir(parents=True,exist_ok=True)
rows=[]
for i in range(33):
    r=34-i
    t=[i,mapping[(i+1)//2],r,42*(r+2),42*r,99,42,84,15,20,60,15,4]
    rows.append(t+[sum(t[4:]),sum(t[4:])-t[3],i in range(15,32,2)])
assert sum(r[3] for r in rows)==stage['synthesis']
assert sum(r[-3] for r in rows)==stage['synthesis_return']
with (out/'synthesis_slots.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['return_slot','quadratic_node','r','forward','point_products','adjoint','norm12','conjugate_scales','norm6','inv6','quarter_scales','recover_norm6','guarded_trace','return_total','extra_static','head_mask_delayed'])
    w.writerows(rows)
service=[]
for i in range(1,16):
    service.append(('extract_return',i,'carry',2 if i==1 else 4,'inverse of source'))
service.append(('extract_return',16,'last pivot',2,'inverse of norm'))
for i in range(8):
    service.append(('converter_return',i,'lower',3,'inverse of norm'))
    service.append(('converter_return',i,'upper',1,'inverse of norm'))
with (out/'quotient_sites.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['stage','index','role','words','additional_mask','parent','streamed','reduction'])
    for item in service:
        # The six-helper kernel now fits at all 32 sites.
        charge=219
        w.writerow([*item,239,charge,239-charge])
assert len(service)==32
calls=read(st/'calls.json')
assert sum(x['static_T'] for x in calls if '/stream >' in x['path'] and '/inverse20 >' in x['path'])==32*20
assert sum(x['static_T'] for x in calls if '/inverse20 >' in x['path'])==188*20
assert sum(x['static_T'] for x in calls if '/compact19 >' in x['path'])==4*19
budget=read(st/'inverse20.json')
assert stats['transformed_place']>0
assert budget=={'6':135,'7':38-stats['transformed_place'],'11':1,'12':3}
assert sum(x['static_T'] for x in calls if 'lift64.py:' in x['path'] and '/inverse12 >' in x['path'])==stats['transformed_place']*64
print('Accounted for 33 synthesis closings and 32 streamed quotient phases.')
