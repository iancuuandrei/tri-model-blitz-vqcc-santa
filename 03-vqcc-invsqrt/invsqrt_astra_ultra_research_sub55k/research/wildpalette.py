# SPDX-License-Identifier: Apache-2.0
"""A realizable 31-weight binomial palette without carry across the fine lane.
Each of 64 central low codes is an ordinary (unwrapped) sum of four of eight
perturbations, after a common subtraction. The table is computed, not fitted."""
from common import *
from itertools import combinations
STEP=1<<29
W0=1<<29
@lru_cache(None)
def tables(off=16):
    u=np.array([0,8,15,16,17,19,22,44],I)
    grid=u-off;P=[(W0+int(z))*(-1 if j<4 else 1)for j,z in enumerate(grid)]
    bits=np.arange(256,dtype=I)
    ones=(bits[:,None]>>np.arange(8))&1
    v=ones@np.array(P,I)
    coarse=np.sum(ones[:,4:],axis=1)-np.sum(ones[:,:4],axis=1)
    fine=v-(coarse<<29)
    Z=np.zeros(512,dtype=I);e=np.zeros_like(Z);spars=[]
    for h in range(8):
        c=h if h<4 else h-8
        good=np.flatnonzero(coarse==c)
        sel=np.unique(fine[good])
        spars.append([h,len(good),len(sel),int(sel.min()),int(sel.max()),int(np.max(np.diff(sel),initial=0))])
        for r in range(64):
            p=good[np.argmin(np.abs(fine[good]-r))]
            Z[(h<<6)|r]=p;e[(h<<6)|r]=int(fine[p])-r
    assert np.all(e[:64]==0)
    return Z,e,P,spars
def quant(w,off=16):
    z,e,p,s=tables(off)
    key=(((w>>29)&7)<<6)|(w&63)
    return (w.astype(U)+e[key.astype(I)].astype(U))<<29
def run():
    trials={}
    for off in (0,10,14,15,16,17,18,19,20,21,22):
        z,e,p,stats=tables(off)
        assert np.all(z<256)
        c=Check()
        for x in chunks(65536):
            u,_=ref(x)
            w=(u+(STEP//2))>>29
            key=(((w>>29)&7)<<6)|(w&63)
            code=z[key.astype(I)]
            val=((w>>6)&((1<<23)-1))<<6
            val+=((w>>32)+((w>>31)&1))<<32
            for i,angle in enumerate(p):val+=(((code>>i)&1)*angle).astype(U)
            v=(val<<29)
            assert np.array_equal(v,quant(w,off))
            c.update(x,v)
        trials[off]=c.result(31,2)
        print(off,c.bad,c.m,c.minx,trials[off]['rotation_eq'],np.max(abs(e)),flush=True)
    z,e,p,stats=tables(16)
    write('wildpalette',dict(shift=16,base_offsets=[0,8,15,16,17,19,22,44],labels=z.tolist(),deviations=e.tolist(),
        angular_ticks=[int(i)*STEP for i in p],stats=stats,scores=trials,
        premise='The encoder input here is rounded from the exact reference, so this is a ceiling on representation quality, not an arithmetic circuit score.'))
if __name__=='__main__':run()
