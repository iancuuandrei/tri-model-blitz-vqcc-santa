# SPDX-License-Identifier: Apache-2.0
from search import *
for m,cr,f1,f2,L,g,off in [(5,0,5,2,7,1,-4),(5,0,5,2,7,1,1),(5,0,5,2,7,2,2)]:
 ch=Chart(m,cr,f1,f2,4)
 H,*_=table(m,cr,L,g,off,1)
 ch.code([0,1,2,3])
 ch.prepare(H,L,mode=0)
 print('g',g,off,H.min(),ch.bady,ch.range,flush=True)
 for i in [0,1,2,3,7,11,15,31,47,63,127,191,255,1048575]:
    print(i+1,ch.k[i],ch.d[i],ch.p[i],ch.u[i],ch.y[i],(ch.err[i]/2.**28/(1<<ch.k[i])),flush=True)
 if not ch.bady:
    t,ix=ch.fit(33,free=True,stop=False)
    print(quick(t),t.get('worst'),flush=True)
