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
with open('../receipts/multiplication-sites.csv','w',newline='')as f:
    w=csv.writer(f);w.writerow(['stage','caller','block','unit','repetitions','raw_static_T']);w.writerows(out)
all_counts=sum(C.values(),Counter())
all_counts['K12_standalone']=all_counts['K12']+2*all_counts['endpoint']
all_counts['K12_incl_aligned']=all_counts['K12_standalone']+all_counts['aligned']
all_counts['paired62']=2*all_counts['aligned']+3*all_counts['jointB']
print(all_counts)
Path('../receipts/multiplication-sites.json').write_text(json.dumps(dict(per_stage=C,total=all_counts),indent=2))
