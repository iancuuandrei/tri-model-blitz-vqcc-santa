# SPDX-License-Identifier: Apache-2.0
"""Cut bounds and an idealized subspace-paging schedule for the 3|8 planes."""
import sys
sys.path.insert(0,'.')
from banks import *
from window import GENERIC
def dimspan(vs):
    return len(span(vs))
for k in GENERIC:
    outs,used,first=extract(f'initial38_27/angle_k_{k}.plan')
    F=FREE
    facs=[(h,g) for y,z,h,g,f in outs]
    n=len(facs)
    allv=F+[v for p in facs for v in p]
    tot=dimspan(allv)
    # cut bound
    worst=0
    for t in range(n+1):
        P=dimspan(F+[v for p in facs[:t] for v in p]); N=dimspan(F+[v for p in facs[t:] for v in p])
        worst=max(worst,P+N-tot)
    # number of initial creations before first product in seed plan
    print(k,'planes',n,'total dim',tot,'free',len(span(F)),'max carry (P cap N)',worst,'seed creations',len(used))
