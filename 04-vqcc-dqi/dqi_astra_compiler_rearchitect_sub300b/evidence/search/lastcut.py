# SPDX-License-Identifier: Apache-2.0
from narrow19 import *
x,w,a,b,pairs,nr,init,signals=geometry()
for j in range(4):
 seq=[i for i in range(4) if j!=i]
 pre=[lin(signals,u)for u in desired(seq)]
 u,v=[lin(signals,z) for z in PAIRS[j]]
 sub=complete(a+x[3:]+w,[u,v])
 big=complete(sub,pre+[u&v])
 assert len(big)==12
 for row in [sub,big]:
    print(j,len(row),*row)
