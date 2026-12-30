# SPDX-License-Identifier: Apache-2.0
"""Only consumes completed rows and independent witnesses. Never builds or starts a search."""
from helpers import *
if psutil.cpu_count()>6:psutil.Process().cpu_affinity([4])
assert len(psutil.Process().cpu_affinity())==1
from collections import Counter
import aggregate, distance38
for name,count in [('sameB_38100',35),('sameB_38601',24),('pickB_38100',226),('pickB_38601',96)]:
    rows=list(aggregate.readtsv('cert_'+name))
    assert len(rows)==len(set(x['i']for x in rows))==count
    assert {x['i']for x in rows if x['result']>=0}=={int(l.split()[0])for l in (res/('cert_'+name+'.wins')).read_text().splitlines()}
sys.argv=['aggregate.py','cert_']
aggregate.main()
distance38.main()
doc=json.loads((res/'cert_aggregate.json').read_bytes())
combined={}
for key,oldname in [('38100','oldB'),('38601','oldA')]:
    p=doc['panels'][key]
    for group,tag in [('R37',oldname),('matched','sameB'),('selected','pickB')]:
        dest=combined.setdefault(group,dict(stats=Counter(),targets={}))
        dest['stats'].update(p[tag]['totals'])
        for t,st in p[tag]['targets'].items():dest['targets'].setdefault(t,Counter()).update(st)
for key,x in combined.items():
    c=x['stats']
    c.pop('unique_at_base',None);c.pop('unique_outputs',None)
    assert c['count']==47945==sum(c[z] for z in ('yes','no','unknown'))
    assert c['base_yes']==0
    print(key,c,flush=True)
assert combined['matched']['stats']['retained']==combined['R37']['stats']['yes']
assert combined['matched']['stats']['unknown']==0
save(res/'metrics.json',dict(VERIFIED=combined,pilot={k:z['total']for k,z in doc['pilot'].items()},
    notes='Two panels. Paired R37 vs matched only. new_parent_ids are row IDs, not unique formulas. Secondary timings include only formerly unknown cases.'))
