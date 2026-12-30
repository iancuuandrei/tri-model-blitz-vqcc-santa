# SPDX-License-Identifier: Apache-2.0
"""Counting witness for binary linear filters preserving each individual field label.
These bounds do not apply to a general nonlinear circuit."""
from math import comb,log2
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
n=4095
def cover(k,b,r,dead,kernel):
    # At most dead whole points are annihilated, and at most kernel nonzero
    # amplitudes per other point. Count all inputs with <=b surviving nodes.
    assert 0<=b<k<=r
    universe=comb(n,k)*n**k
    good=0
    for i in range(min(dead,k)+1):
        rest=k-i
        tail=sum(comb(rest,j)*(n-kernel)**j*kernel**(rest-j) for j in range(min(b,rest)+1))
        good+=comb(dead,i)*comb(n-dead,rest)*n**i*tail
    bits=((universe-1)//good).bit_length()
    assert (good<<(bits-1))<universe<=good<<bits
    return dict(total_cases=universe,upper_covered=good,log2_needed=log2(universe/good),minimum_selector_bits=bits)
def bound(r,b):
    # Input S0..S_(2r-1), output U0..U_(2b-1).
    # In each Frobenius component enumerate the exact admissible support of the initial polynomial.
    allowed={}
    for p in range(12):
        jump=(1<<(12-p))%n
        assert (jump*(1<<p))%n==1
        supported=[t for t in range(2*r) if all((t+j*jump)%n<2*r for j in range(2*b))]
        assert supported==list(range(max(0,2*r-(2*b-1)*jump)))
        if supported:allowed[p]=[jump,supported[-1]]
    largest=max(t[0] for t in allowed.values())
    powers=[(largest*(1<<p))%n for p in allowed]
    assert max(powers)==largest and min(powers)==1
    dead=max(t[1] for t in allowed.values())
    assert dead==2*(r-b)
    return dict(allowed_p_jump_degree=allowed,after_frobenius_amplitude_exponents=powers,
         linear_field=cover(r,b,r,dead,0),linear_binary=cover(r,b,r,dead,largest-1))
v={str(b):bound(35,b) for b in (1,2,3,4,8,16)}
for k,a in v.items():print(k,"field",a["linear_field"]["minimum_selector_bits"],"binary",a["linear_binary"]["minimum_selector_bits"])
receipt={"VERIFIED":{"scope":"Exact bound for selecting a fixed linear map from a predetermined finite family preserving positions on every singleton. Covers all inputs of weight exactly 35.",
        "by_max_surviving_nodes":v}}
(root/"receipts"/"filters.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
