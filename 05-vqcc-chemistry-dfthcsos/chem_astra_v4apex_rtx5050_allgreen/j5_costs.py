# SPDX-License-Identifier: Apache-2.0
"""Cap-aware selection. Use J=5 for decisions after the compiler results."""
from resources import HERE,costs,csv_file
import math,csv
def single(shape,lam):
    x=costs(shape,lam)["by_J"][0]
    assert x["J"]==5 and x["loaders"]==15
    a,b,c=shape
    d=dict(R=a,B=b,C=c,**x,cap=128,scratch=128-x["selection_qubits"]-35)
    for target in (225,240,243.73,284.67):
        lim=(target*1e6/(lam*x["Q"])-x["T_without_loaders"])/2
        d[f"ccx_per_pass_strict_sub_{target}M"]=math.ceil(lim)-1
    return d
if __name__=="__main__":
    rows=[]
    for item in csv.DictReader((HERE/"costs.csv").open()):
        if int(item['J'])!=5: continue
        r=single(tuple(int(item[k]) for k in ("R","B","C")),46.925)
        assert r["T_without_loaders"]==int(item["T_without_loaders"]) and r["Q"]==int(item["Q"])
        r["strictly_better_than_R11_both_at_J5"]=int(item["beats_same_J"])
        rows.append(r)
    csv_file(HERE/"j5_costs.csv",rows)
    print("J5",len(rows),"both",sum(v["strictly_better_than_R11_both_at_J5"] for v in rows))
