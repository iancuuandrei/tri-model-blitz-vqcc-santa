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
    from exception import offset,adjust_pre_div2
    from numeric import main
    x=np.arange(1,256,dtype=np.int64)
    k,q,p,_,_=adjust_pre_div2(x)
    y,_=main(q,2*p+correction()[(p>>7)+2048])
    t.w[:255]=observable(y,k)
    t.error[:255]=((t.w[:255].astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-t.tar[:255]).view(np.int64)
    for count in (0,1):
        for mask in (None,0):
            test=t.lp(drop=count,mask=mask,stop=False)[0]
            print('wave11 LP',33-count,'mask',mask,test['margin'],test['worst_x'],flush=True)
    from angles import fit as rational,WITNESS
    fit=t.lp(mask=0)[0]
    print('full fit',fit['margin'],fit['rows'],flush=True)
    ref=rational()
    assert fit['margin']==ref['margin']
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
