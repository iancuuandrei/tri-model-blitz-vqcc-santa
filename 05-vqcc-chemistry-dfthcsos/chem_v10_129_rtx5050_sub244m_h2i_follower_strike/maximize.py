# SPDX-License-Identifier: Apache-2.0
from waves import *
def polish(p):
    q,e,w,o=source('fixed2')
    best=(46.932392804702246,w,o)
    # Constrained line searches on short fixed-angle coupled continuations.
    for j,beta in enumerate((9e-6,1.9e-5,4.e-5)):
        guard(t)
        x=p.chem;x.e=e
        _,w,o=best
        wh,oh,st=co.fit(x,q,w,o,280,25.,beta,.01992)
        u=co.decode(q[N:],e)
        for frac in [1.,.72,.45,.26,.13,.06]:
            a=w+frac*(wh-w);b=o+frac*(oh-o)
            y=co.tensor(u,a)
            a,b=co.gap_retract(x,y,a,b)
            m=metrics(p,q,e,a,b)
            log('line',name='lower',beta=beta,frac=frac,**m)
            if max(m['e1_mHa'],m['e2_mHa'])<=19.9998 and m['lambda_eff']<best[0]-1.e-7:
                best=(m['lambda_eff'],a,b)
                break
        if frac<.13:break
    if best[0]<46.93239:
        _,w,o=best
        endpoint(p,'lower',q,e,w,o,spec100,{10,12,14},4,.000012)
