# SPDX-License-Identifier: Apache-2.0
"""Screen reduced and extended fractional precision and direct division variants."""
from tuner import *
from predict import run as plan
for m,cr,f1,f2,L,g in [(5,0,5,3,7,1),(6,1,5,2,8,1),(6,1,6,3,8,0),(5,1,6,3,7,0),(6,0,5,3,8,1),(5,0,6,3,7,1),(5,1,5,2,7,1)]:
    tag=f'analysis/sel{m}{cr}{f1}{f2}_{L}{g}.json'
    if Path(tag).exists():continue
    print(tag,flush=True)
    ok=tryall(m,cr,f1,f2,4,L,g,[1,0,2,-1,3,-2,-3,-4,-5,4])
    if ok:plan(tag)
