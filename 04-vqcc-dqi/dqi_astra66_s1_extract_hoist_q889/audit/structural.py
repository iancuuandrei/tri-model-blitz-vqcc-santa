# SPDX-License-Identifier: Apache-2.0
"""Linear spans of the baseline joint cells. Only assertions about the exact listed product basis."""
from runner import A,ce,ext,W,pk,endpoint
from blocks import rank
from extension24_tensor import tensor_value
import json
def census():
    jb=[];end=[]
    for a in range(1,7):
        for j in (range(a) if a<3 else range(2,a)):
            r=ce._kappa(a)^ce._kappa(j)
            g=ext.g0(a,j)
            ts=pk.jb186_terms_for_pair(r,g)
            checked=0
            for i in range(24):
                h=1<<i
                coord=h^ce.F.mul(h>>12,2*ce.ORDER[a])
                rad=(ce._sqrt(h&4095)^ce.F.mul(ce._sqrt(h>>12),g))|(ce._sqrt(h>>12)<<12)
                for k in range(24):
                    ans=ce._kmul(coord,1<<k)|(ce._kmul(rad,1<<k)<<24)
                    assert tensor_value(ts,h,1<<k)==ans
                    checked+=1
            jb.append(dict(node=a,old=j,T=len(ts),rank=span(ts),basis=checked))
    for a in range(7,17):
        t=endpoint.endpoint_terms(a,False)
        end.append(dict(node=a,T=len(t),rank=span(t),basis=576))
    # Freeze all projective values and vary just the second raw derivative.
    # An affine permutation at any nonzero pivot reaches the entire field.
    # Even the subfield alone covers every possible 12-bit norm.
    norms={ce._kmul(x,x) for x in range(4096)}
    assert norms==set(range(4096))
    result=dict(jb186=jb,endpoints=end,norm_images=len(norms),
        scope='Rank tests concern only linear recombination of the fixed binary products.')
    print(result)
    (W/'structural.json').write_text(json.dumps(result,indent=2))
def span(terms):
    cols=[sum(y<<(24*i) for i in range(24) if (x>>i)&1) for x,y,z in terms if z]
    return rank(cols)
if __name__=='__main__':census()
