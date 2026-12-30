# SPDX-License-Identifier: Apache-2.0
"""Additional single-coordinate witnesses for affine maps only, from translated multiplicative subgroups."""
from tower import ELEM
from fixtures import mul
from tail import power
from obstruction import spaces,image
def verify():
    sub=set(map(int,ELEM[:64]));allx=range(4096)
    rows=[]
    for m in (3,7):
        powm=[power(x,m) for x in allx]
        mu=[x for x in allx if powm[x]==1]
        assert len(mu)==m and set(mu)<=sub
        table={x: [mul(x,u) for u in mu] for x in allx}
        for k in (range(3) if m==3 else (0,)):
            r=m<<k
            g={power(int(x),r) for x in sub if x}
            found=set()
            for step,basis in enumerate(spaces(k),1):
                t=image(basis)
                I=set(t)
                S={t[d] for d in sub}
                good={x for x in I if x and all(u in I for u in table[x])}
                ds={x for x in S if x and all(u in S for u in table[x])}
                # x*mu has complete inverse images under the additive polynomial.
                # For each zeta, d*zeta has a preimage in the low subfield.
                here={powm[x]^powm[x^d] for d in ds for x in good if x^d}
                here.discard(0)
                for x in here:
                    if x not in found:found.update(mul(x,y) for y in g)
                if len(found)==4095:break
            assert len(found)==4095 and 0 not in found
            rows.append(dict(r=r,coordinate=35-r,nonzero_differences=len(found),tested_subspaces=step))
    return rows
if __name__=="__main__":print(verify())
