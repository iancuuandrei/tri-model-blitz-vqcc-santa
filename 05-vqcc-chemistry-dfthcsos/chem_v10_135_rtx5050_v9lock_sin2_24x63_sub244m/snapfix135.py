# SPDX-License-Identifier: Apache-2.0
"""Retain the best feasible intermediate instead of the last offset projection."""
import numpy as np
from common import N,log
import coupled as co
from snap132 import snap_h2i_manifold
def monotone(raw,q,e,u,w,o,protected,cycles=3):
    q=q.copy()
    y=co.tensor(u,w)
    hist=[]
    for i in range(cycles):
        one=co.decode(q[:N],e)
        before,H=co.summary(raw,y,w,o,one)
        best=before['e1_mHa'],o,H
        for target in [3.91491205,float(before['E_gap'])]:
            alt,s=snap_h2i_manifold(one,u,w,o,raw.base,raw.g0,gap_target=target,max_iter=55)
            m,h=co.summary(raw,y,w,alt,one)
            assert abs(m['e1_mHa']-s['end_e1_mHa'])<1e-6
            improved=bool(m['E_gap']>3.914898 and m['Lambda']>49 and m['lambda_eff']<=before['lambda_eff']+.00500001 and m['e1_mHa']<best[0]-1e-8)
            hist.append(dict(**s,round=i,target=target,kept=improved))
            if improved:best=m['e1_mHa'],alt,h
            if improved and best[0]<19.5:break
        loss,o,H=best
        alt,_,_=co.polish_one(H,q[:N],e,rounds=8,protected=protected)
        m,_=co.summary(raw,y,w,o,co.decode(alt,e))
        if m['e1_mHa']<loss:
            q[:N]=alt
            loss=m['e1_mHa']
        log('monotone_snap',cycle=i,before=before['e1_mHa'],after=loss)
        assert loss<=before['e1_mHa']+1e-8
        if loss<=19.5 or loss>before['e1_mHa']-1e-7:break
    return q,o,hist

