# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Modified S1 #66 2026-12-27. Ten quotient payments include the chart exit.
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
assert stats['stream220']==22 and stats['s1_chart_return']==10 and stats['s1_transformed_keep']==2
stage={s['stage']:s['static_T'] for s in read(st/'full.resources.json')['stages']}
mapping=read(st/'placement.json')['order']
out=here/'receipts/accounting'
out.mkdir(parents=True,exist_ok=True)
rows=[]
for i in range(33):
    r=34-i
    t=[i,mapping[(i+1)//2],r,42*(r+2),42*r,99,42,84,15,19,60,15,4]
    rows.append(t+[sum(t[4:]),sum(t[4:])-t[3],i in range(15,32,2)])
assert sum(r[3] for r in rows)==stage['synthesis']
assert sum(r[-3] for r in rows)==stage['synthesis_return']
with (out/'synthesis_slots.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['return_slot','quadratic_node','r','forward','point_products','adjoint','norm12','conjugate_scales','norm6','inv6','quarter_scales','recover_norm6','guarded_trace','return_total','extra_static','head_mask_delayed'])
    w.writerows(rows)
service=[]
for i in range(1,16):
    service.append(('extract_return',i,'carry',2 if i<=2 else 4,'inverse of source'))
service.append(('extract_return',16,'last pivot',2,'inverse of norm'))
for i in range(8):
    service.append(('converter_return',i,'lower',3,'inverse of norm'))
    service.append(('converter_return',i,'upper',1,'inverse of norm'))
with (out/'quotient_sites.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['stage','index','role','words','additional_mask','parent55_with_exit','candidate_with_exit','reduction'])
    saved=0
    for item in service:
        stage_name,i=item[:2]
        merged=stage_name=='extract_return' and i>=7
        old=218+84*merged
        new=(293 if i<=8 else 294) if merged else 218
        saved+=old-new
        w.writerow([*item,old,new,old-new])
assert len(service)==32 and saved==82
print('Accounted for 33 synthesis closings, 22 streams and 10 chart returns.')

calls=read(st/'calls.json')
def counted(token):
    return sum(x['static_T'] for x in calls if token in x['path'])
assert counted('phase17_component.py:')==7*17
assert counted('/phase_inverse_trace_twelve >')==7*59
assert counted('/phase_inverse_twelve_polynomial >')==3*27
assert counted('multi_qphase.py:')==7*59+3*27
assert counted('leaf_schedule.py:')==190+202
assert counted('ripple22.py:')==9*24
assert counted('/narrow19 >')==195*19
assert counted('/fresh17 >')==10*17
assert counted('/compact19 >')==0
assert counted('/reduced17 >')==4*17
assert counted('retire_child.py:')==17*2
assert stats['transformed_place']==44 and stats['phase77']==15 and stats['phase17']==7 and stats['hybrid21']==9
assert read(st/'inverse20.json')=={'6':128,'7':6,'11':2,'12':2}
print('Verified narrow, retained-child and wide reciprocal counts.')

