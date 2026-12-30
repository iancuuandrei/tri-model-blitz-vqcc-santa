# SPDX-License-Identifier: Apache-2.0
"""A scope test for transferring the degree witness from moments to a rational state."""
from boolean import mul
from retain import div
from check import root
import json
count=0;rows=[]
for r in range(2,36):
    for j in range(12):
        # The same support families used to select a nonzero component of any mask.
        nodes=[(1<<j)+i for i in range(r)]
        top=1
        for a in nodes:top=mul(top,a)
        c=div(nodes[0],top)
        assert mul(c,top)==nodes[0] and mul(c,0)==0
        # The rational state has sigma_r=top precisely when no node is missing,
        # and sigma_r=0 on every proper subset. The amplitude witnesses are free.
        for value in (0,top):
            reconstructed=0
            for b in range(12):
                if (value>>b)&1:reconstructed^=mul(c,1<<b)
            assert reconstructed==(nodes[0] if value else 0)
        if r==35:rows.append(dict(first=nodes[0],last=nodes[-1],top=top,map_constant=c))
        count+=1
out={"VERIFIED":{"fixed_support_families":count,"r35":rows,"mismatches":0,
    "scope":"On each fixed family, the canonical position equals a family-specific linear function of sigma_r. This does not give one linear function for all supports."}}
(root/'receipts'/'degree_ro.json').write_text(json.dumps(out,indent=2)+'\n',encoding="utf-8")
print("VERIFIED degree scope:",count)
