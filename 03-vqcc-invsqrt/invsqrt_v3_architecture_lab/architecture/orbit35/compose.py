# SPDX-License-Identifier: Apache-2.0
"""Calibrate the jointly synthesized correction and join the physical pieces."""
from env35 import *
import sum35,short_end as End,short_clean,short_pair,short_body,short_parity,assemble
from itertools import combinations
from synth import pack
from prefix import solve
from class_opt import one_product
from logic import factors
from short_audit import E,T
sys.path.insert(0,str(ROOT.parent/'o35_div1'))
import div1_opt
def config():return read(W/'body_select0.json')
def opt_front():
    short_pair.build=div1_opt.build
    return short_clean.clean(True)
def sample(cfg,sl):
    db=front(0)[sl]
    v=db['q'].astype(np.int64)-64;k=db['k'].astype(np.int64)
    u=sum35.transform2(db['p'].astype(np.int64))
    keys,A=short_body.inputs(db,u&~1)
    actual=u^np.bitwise_xor.reduce(A[:,[keys.index(tuple(b))for b in cfg['cnot']]],1)
    y,r=E.main_m(64+v,actual,6)
    return u,v,k,y,r
def classifiers(cfg):
    _,v,k,y,r=sample(cfg,slice(0,255))
    cols=[(w>>b)&1 for w,n in [(y,25),(v,2),(r,2)]for b in range(n)]
    terms=[()]+[(i,)for i in range(len(cols))]+list(combinations(range(len(cols)),2))
    arr=[(1<<len(k))-1]+[pack(x)for x in cols]+[pack(cols[i]&cols[j])for i,j in combinations(range(len(cols)),2)]
    mask=solve(arr,pack(k>=8))
    assert mask is not None
    hi=[term for i,term in enumerate(terms)if mask>>i&1]
    lo=one_product([x[:63]for x in cols],(k[:63]==8).astype(int))[1]
    return hi,lo
def calibrate():
    cfg=config()
    w=np.zeros(N,np.int64)
    for sl in batches():
        u,v,k,y,r=sample(cfg,sl)
        assert np.all((u>=-(1<<20))&(u<(1<<20)))
        w[sl]=T.obs_standard(y,k)
    ref=short_parity.cache()
    e=((w.astype(np.uint64)<<28)-ref['ref']).view(np.int64)
    margin=ref['tol']-np.abs(e+short_parity.apply(w,cfg['phase_fit']['delta']))
    print('original margin',margin.min(),flush=True)
    fit=short_parity.lp(w,cfg['phase_fit'],ref)
    assert fit['margin']>0 and fit['bias']==0
    print('recalibrated',fit['margin'],fit['phase'],flush=True)
    cfg['phase_fit']=fit
    save('calibration.json',cfg)
def build(name='combined'):
    if not (ROOT/'calibration.json').exists():calibrate()
    cfg=read(ROOT/'calibration.json')
    End.classifiers=classifiers
    f=assemble.alt_front(opt_front)
    b=assemble.alt_back(lambda:End.make(cfg,high_t=False)[0])
    mid=sum35.run()
    return assemble.build(name,mid,f,b,phase=cfg['phase_fit']['phase'])
if __name__=='__main__':build()
