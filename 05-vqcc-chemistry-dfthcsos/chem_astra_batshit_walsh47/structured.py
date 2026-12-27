# SPDX-License-Identifier: Apache-2.0
"""A restricted product solve over a complete five-bit bank subalgebra.
For fixed outer parts a,b, the missing (a+x)(b+y) class is linear in x,y
because xy is a five-bit function and the current cache contains them all.
"""
import sys
sys.path.insert(0,'inherited')
from retime import *
from itertools import combinations
def setup(small=(0,1,2,3,4)):
    lowpart=[FREE[j+1] for j in small]
    H=FREE.copy()
    initial=[]
    for deg in range(2,6):
        for ix in combinations(range(5),deg):
            left=lowpart[ix[-1]];right=ALLH
            for i in ix[:-1]:right&=lowpart[i]
            initial.append((left,right));H.append(left&right)
    assert len(span(H))==35
    L=[ALLH,*lowpart,*H[9:]]
    O=[x for x in FREE[1:] if x not in lowpart]
    return initial,H,L,O
