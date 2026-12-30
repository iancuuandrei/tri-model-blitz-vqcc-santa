# SPDX-License-Identifier: Apache-2.0
from local154 import *
m,engine=init()
np=m.np
a=m.SimpleNamespace(smoke=True,engine=engine,winners=root/'chem_v10_a100_overnight/job04c_winners',shapes='11_127_35,11_127_37')
b=m.Backend(a,here)
scan=m.discover(a,b)
assert len(scan['tasks'])==2
for t in scan['tasks']:
 c=int(t['name'][-2:])
 info=t['stiffpack']
 mapped=m.json_at(s150/f'chem/mapping_{c}.json')
 edge=m.json_at(s150/f'chem/stiff_{c}.json')
 info['max_delta_trace']=float(abs(np.array(info['trace_e2'])-np.array(edge['values'])[:,1]).max())
 assert info['max_delta_trace']<1e-10
 assert mapped['new_to_old']==info['order_new_to_old']
 assert info['bit_identical'] and info['max_diff']==0 and info['mHa_delta']==[0,0]
 q,e,w,hi=m.load_state(source(c))
 st=m.load_state(Path(t['path']))
 x,y,*_=m.apply_packing(st,info)
 assert np.array_equal(e,y)
 diff=float(np.max(abs(abs(np.einsum('ij,ij->i',m.decode(x,y),m.decode(q,e)))-1)))
 assert diff<1e-14
 info['car5_unit_dot_error']=diff
 info['stiff_source']=str(source(c))
 info['stiff_source_sha256']=m.sha(source(c))
 info['car5_metrics']=m.raw_check(b.service.raw,q,e,w,hi,True)
 assert info['car5_metrics']['passes']
 print(c,info['max_delta_trace'],info['reduction_pct'],diff,info['car5_metrics'])
b.close()
scan.update(status='PASS',peak_rss_bytes=peak())
m.write_json(here/'replay.json',scan)

