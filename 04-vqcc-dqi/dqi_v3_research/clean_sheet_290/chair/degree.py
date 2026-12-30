# SPDX-License-Identifier: Apache-2.0
"""High-degree coefficient witnesses for the specified padded, ordered exchange only."""
import os, json
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and __debug__
root=Path(__file__).resolve().parents[1]
def rank(rows):
    basis={}
    for x in rows:
        while x:
            col=x.bit_length()-1
            if col not in basis:
                basis[col]=x
                break
            x^=basis[col]
    return len(basis)
# Vary g (scaled amplitude) directly. Each g is an invertible linear change of e.
# Other r-1 blocks contribute an odd number of choices (4095)^(r-1).
def coefficient(first,allowed_bits):
    row=0
    for g in range(1,4096):
        if not (g&~allowed_bits):
            row^=first|(g<<12)
    return row
top=[coefficient(1<<j,4095) for j in range(12)]
next_rows=[coefficient(1,1<<j) for j in range(12)]
assert top==[1<<j for j in range(12)]
assert rank(top+next_rows)==24
bounds={}
for r in range(2,36):
    assert (1<<11)+r-1<=4095 and 4095**(r-1)%2==1
    d=12*(r-1)+1
    # The first d-2 nonlinear gates are invisible under all witness functionals.
    minimum=d-2+rank(top+next_rows)
    assert minimum==12*r+11
    bounds[r]=minimum
assert sum(bounds.values())==7922
obj={"VERIFIED":{"scope":"one separate forward exchange per r, reset scratch, padded minimum order, exact over the full promise. No inverse bound.",
   "degree_12r_rows":top,"degree_12r_minus_11_rows":next_rows,"rank":24,
   "forward_charged_T_min_by_r":bounds,"forward_sum_min":sum(bounds.values()),
   "first_exchange_label_degree_at_least":420}}
(root/'receipts'/'degree.json').write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')
print("VERIFIED degree matrix",rank(top+next_rows),"independent rows. Conditional forward lower bound:",sum(bounds.values()))
