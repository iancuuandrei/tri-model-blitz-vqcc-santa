# SPDX-License-Identifier: Apache-2.0
"""Raw arithmetic trace only. Later jet and cache edits are separately charged."""
from collections import defaultdict, Counter
import csv,json
from pathlib import Path
C=defaultdict(Counter)
out=[]
for r in json.load(open('stack/calls.json')):
    t=r['path'].split(' > ')
    n=r['static_T']
    if not any(z.endswith('/selected')for z in t):continue
    where=t[-3]
    if '/xor_product' in where:
        where=t[-4]
        if '/init_norm' in where:where=t[-5]+' over '+where
        small=any(k in where for k in ('nested_norm_inverse.py','npclose.py:62/','npclose.py:53/','npclose.py:70/','phase6.py','return_pass.py','polarized_gf16_kernels.py:1845/','polarized_gf16_kernels.py:1885/','polarized_gf16_kernels.py:1788/','polarized_gf16_kernels.py:1865/','polarized_gf16_kernels.py:1799/'))
        label,unit=('K6',15)if small else('K12',42)
    elif '/altered' in where:label,unit='aligned',166
    elif '/product' in where:label,unit='L24',99
    elif 'rank_one_endpoint' in where:label,unit='endpoint',84
    elif 'fused_crt_synthesis' in where:label,unit='K12',42
    elif '_joint_half_jb186' in where:label,unit='jointB',186
    elif 'terminal_jet_native' in where:label,unit='oldJet',153
    elif 'quotient_phase62' in where or 'phase_inverse12' in where:label,unit='phase subgroup',1
    else:raise ValueError(where)
    assert n%unit==0,(where,n)
    C[r['stage']][label]+=n//unit
    out.append([r['stage'],where,label,unit,n//unit,n])
with open('../receipts/multiplication-sites-19.csv','w',newline='')as f:
    w=csv.writer(f);w.writerow(['stage','caller','block','unit','repetitions','raw_static_T']);w.writerows(out)
all_counts=sum(C.values(),Counter())
all_counts['K12_standalone']=all_counts['K12']+2*all_counts['endpoint']
all_counts['K12_incl_aligned']=all_counts['K12_standalone']+all_counts['aligned']
all_counts['paired62']=2*all_counts['aligned']+3*all_counts['jointB']
from collections import Counter
observed=json.loads(Path('../ind/stack/multipliers.json').read_text())
calls=Counter()
charges=Counter()
for key,number in observed.items():
    u=key.split()
    assert u[1:5]==['active','12','12','12']
    loc=u[6]if 'xor_product'in u[5]else u[5]
    if 'init_norm'in loc:loc=u[7]+' over '+u[6]
    calls[u[0],loc]+=number
for st,loc,block,unit,number,T in out:
    if block=='K12':charges[st,loc]+=number
assert not charges-calls
free=calls-charges
assert all(any(label in loc for label in ('classical_scale','multi_qphase')) for st,loc in free)
assert sum(calls.values())==3107 and sum(charges.values())==2935 and sum(free.values())==172
all_counts['K12_google_dispatch']=sum(calls.values())
all_counts['K12_google_classical_control']=sum(free.values())
all_counts['K12_google_quantum_control']=sum(charges.values())
Path('../receipts/classical-products.json').write_text(json.dumps([dict(stage=st,caller=loc,calls=v)for(st,loc),v in free.items()],indent=2))
print(all_counts)
Path('../receipts/multiplication-sites-19.json').write_text(json.dumps(dict(per_stage=C,total=all_counts),indent=2))
