# SPDX-License-Identifier: Apache-2.0
from screen import *
from router import observable
from folded import correction
from probe import fit
import time
def capture(t,m,ix):
    n=33
    d=np.array(m['delta'],dtype=np.int64)
    sub=t.w[ix]
    side=t.error[ix]+(((sub[:,None]>>np.arange(n))&1)@d)
    slack=t.tol[ix]-np.abs(side)
    good=slack<=m['margin']+128
    return (ix[good]+1).tolist(),np.sign(side[good]).tolist()
def probe():
    t=Chart('root')
    for bias in (-4,-3):
        h=spec(8,13,4,bias,0)
        t.prepare(h,(0,1,3,2),4)
        for i in range(0,1048576,65536):
            ix=slice(i,i+65536)
            t.w[ix]=observable(t.w[ix]>>t.k[ix],t.k[ix])
        orig=t.w.copy()
        for mask in [0,1,2,3,6,9,10,12,5,4,8,7,11,13,14,15]:
            t.w[:]=orig^((mask>>(t.k.astype(np.int64)&3))&1)
            t.error=((t.w.astype(np.uint64)<<28)-t.tar).view(np.int64)
            r,ix=t.lp(mask=0)
            print(bias,mask,int(r['bound']),r.get('charge'),flush=True)
            if r.get('charge',1e9)<236.46:
                print(capture(t,r,ix),flush=True)
if __name__=='__main__':probe()
