# SPDX-License-Identifier: Apache-2.0
"""Exact distribution of the first nonempty bin, independent of weights within a fixed k."""
import json,math
from pathlib import Path
C=math.comb
def count(k):
    bins=[255]+[256]*15
    a=[sum(C(size,j)*C(sum(bins[i+1:]),k-j) for i,size in enumerate(bins)) for j in range(1,k+1)]
    den=C(4095,k)
    assert sum(a)==den and a[-1]>0
    return dict(k=k,denominator=str(den),counts=list(map(str,a)),one=a[0]/den,two=a[1]/den,
                three=a[2]/den,at_least_four=sum(a[3:])/den,all_in_one=a[-1]/den)
s=[count(34),count(35)]
print("VERIFIED",[(v["k"],v["at_least_four"]) for v in s])
(Path(__file__).resolve().parents[1]/"receipts"/"occupancy.json").write_text(json.dumps({"VERIFIED":s},indent=2)+"\n",encoding="utf-8")
