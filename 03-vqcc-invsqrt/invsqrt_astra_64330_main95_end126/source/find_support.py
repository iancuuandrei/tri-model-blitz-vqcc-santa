# SPDX-License-Identifier: Apache-2.0
"""Find the tight input rows of the fixed-bias LP by complete enumeration."""
import numpy as np,json
from core import ROOT
from router import observable
from screen import Chart,arr,lib
from folded import correction

def support():
    t=Chart('root')
    t.prepare(correction(),(0,1,3,2),4)
    for i in range(0,1048576,65536):
        ix=slice(i,i+65536)
        t.w[ix]=observable(t.w[ix]>>t.k[ix],t.k[ix])
    t.error=((t.w.astype(np.uint64)<<28)-t.tar).view(np.int64)
    from angles import fit as rational,WITNESS
    fit,_=t.lp(mask=0)
    print('full fit',fit['margin'],fit['rows'],flush=True)
    ref=rational()
    assert abs(fit['margin']-ref['margin'])<=20
    d=np.array(ref['delta'],dtype=np.int64)
    table=np.zeros((3,2048),np.int64)
    for i in range(11):
        table[:,1<<i:2<<i]=table[:,:1<<i]+d[i::11,None]
    low=np.zeros(2,np.int64)
    count=lib.sep(t.n,*arr(t.w,t.error,t.tol,table),0,ref['margin']+128,*arr(low,t.ids,t.gaps))
    active=t.ids[:count].astype(np.int64)
    gaps=t.gaps[:count]
    w=t.w[active]
    matrix=np.column_stack([((w[:,None]>>np.arange(33))&1),np.where(t.error[active]+(((w[:,None]>>np.arange(33))&1)@d)>=0,1,-1)])
    print('active',count,'rank',np.linalg.matrix_rank(matrix),'range',gaps.min(),gaps.max(),flush=True)
    print('indices', (active+1).tolist()[:48],flush=True)
    assert tuple(active+1)==WITNESS
    assert np.linalg.matrix_rank(matrix)==34
    (ROOT/'tmp'/'active.json').write_text(json.dumps((active+1).tolist()))
if __name__=='__main__':support()
