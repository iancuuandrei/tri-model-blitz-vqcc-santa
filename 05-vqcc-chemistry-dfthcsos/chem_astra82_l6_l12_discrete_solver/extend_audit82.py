# SPDX-License-Identifier: Apache-2.0
"""Append extra endpoint and chain trials to the already replayed main set."""
import audit82 as a
from audit82 import *
import csv
def rows(f):
    with open(f,newline='') as inp:return list(csv.DictReader(inp))
def extend():
    data=read('verifications')
    for p,r in data['traces'].items():assert sha(p)==r['sha256']
    checked.update(data['traces']);archives.update(data['archives'])
    files.update(data['trace_receipts']);linked.update(data['passes'])
    a.base_cc=evidence('gauge','angle')['ccx']
    extra=[r for r in rows('single_recovery.csv') if r['protocol']=='extra']
    for m,L in [(24,12),(22,12),(18,12),(16,12),(30,6),(22,6)]:
        key=f'pair_{m}_{L}';name=f'j{m}_{L}'
        extra.append(single(key,m,L,'pair'))
        extra.append(single(name,m,L,'pair_polish'))
    for m in (18,16):extra.append(single(f'end{m}',m,12,'extended'))
    csvwrite('single_recovery.csv',extra)
    grid=[r for r in rows('multi_follower_scaling.csv') if r['protocol'] not in ('low24','low22')]
    for m in (24,22):
        last_n=0;last=0.
        for n in ([1,2,4,6,8,10,11] if m==24 else [1]):
            name=f'low{m}_{n:02d}' if n>1 else f'j{m}_12'
            row=multi(name,m,12,n,f'low{m}')
            row['marginal_e2_per_follower']=(row['delta_e2_mHa']-last)/(n-last_n)
            last_n=n;last=row['delta_e2_mHa']
            grid.append(row)
    csvwrite('multi_follower_scaling.csv',grid)
    save('results/all_verified.json',dict(archives=archives,passes=linked,traces=checked,trace_receipts=files,peak=check()))
if __name__=='__main__':extend()

