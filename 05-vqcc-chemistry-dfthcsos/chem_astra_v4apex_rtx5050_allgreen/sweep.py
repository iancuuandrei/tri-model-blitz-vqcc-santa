# SPDX-License-Identifier: Apache-2.0
from time import perf_counter
t0=perf_counter()
import math
from resources import costs, csv_file, HERE
base=(11,127,37)
shapes=[base,(10,127,41),(10,127,43),(10,127,44)]+[(r,b,c) for b,lo,hi,ca,cb in [(63,24,34,20,28),(95,14,18,24,30),(111,12,14,29,34)] for r in range(lo,hi+1) for c in range(ca,cb+1)]
L=46.925
baseline=costs(base,L)["by_J"]
all_rows=[]
def beats(v,ref):
    return int(all(v[k]<ref[k] for k in ["model_neon_score","model_48_score"]))
for s in shapes:
    r,b,c=s
    for v,ref in zip(costs(s,L)["by_J"],baseline):
        rec=dict(R=r,B=b,C=c,RB=r*b,RC=r*c,**v,beats_same_J=beats(v,ref),beats_baseline_J10=beats(v,baseline[-1]))
        for target in (225,240,243.73):
            rec[f"ccx_per_pass_strict_sub_{target}M"]=math.ceil((target*1e6/(L*v["Q"])-v["T_without_loaders"])/2)-1
        all_rows.append(rec)
        if v['J']==10 and (c in [20,22,23,24,25,26,27,28] and b==63 and r%2==0 or b in (95,111) and c in [26,27,29,30,31,34] or b==127):
            print(s,v['Q'],v["T_without_loaders"],round(v['model_neon_score']/1e6,3),round(v['model_48_score']/1e6,3),rec["beats_baseline_J10"])
csv_file(HERE/"costs.csv",all_rows)
print(len(shapes),len(all_rows),perf_counter()-t0)
