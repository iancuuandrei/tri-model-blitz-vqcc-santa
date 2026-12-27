# SPDX-License-Identifier: Apache-2.0
"""Emit and price all narrow fields. These counts precede affine rewriting."""
import sys,traceback,gc
from build import *
import time
def sample_small(c,sp):
    x=np.arange(1,385,dtype=np.int64)
    x[256:]=np.random.default_rng(1284).integers(1,3133453,len(x)-256)
    k,q,p,u,y,r=oracle.words(x,c.variant)
    target=oracle.phase(y,k,sp['angles'])
    s=K.Sim(len(x),c.cap)
    s.set_word(range(22),x)
    start=s.q.copy();s.run(c.ops)
    diff=(s.ang+(s.sign.astype(np.uint64)<<63)-target).view(np.int64)
    assert np.array_equal(start,s.q) and not diff.any(),(np.sum(start!=s.q),np.sum(diff!=0))
def generate(tag,W):
    name=f'{tag}_w{W}'
    sp=dict(lift.config(tag),tag=name,W=W)
    path=ROOT/'analysis'/f'{name}.json'
    path.write_text(json.dumps(sp,indent=2)+'\n')
    c,meta=compile_circuit(name)
    del meta['rows']
    assert meta['peak']==sp['s'][0]+5+W
    meta['n_ops']=len(c.ops)
    meta['C_rot']=sp['angles']['charge']
    meta['projection']=meta['peak']*(meta['estimate']+meta['C_rot']+1)
    sample_small(c,sp)
    meta['checked_rows']=384
    return meta
def run():
    target=ROOT/'analysis/narrow_budgets.json'
    out=json.loads(target.read_text()) if target.exists() else {}
    for W in [23,22,21]:
        for tag in ['cr8u','dd8u','cr9','dd9','cr10u','dd10u']:
            key=f'{tag}_w{W}'
            if key in out and 'estimate' in out[key]:continue
            print('price',tag,W,flush=True)
            try:
                meta=generate(tag,W)
                out[key]=meta
                print('ok',key,meta['Q'],meta['estimate'],meta['projection'],flush=True)
            except Exception as e:
                traceback.print_exc()
                out[key]=dict(error=str(e))
            target.write_text(json.dumps(out,indent=2)+'\n')
            gc.collect()
if __name__=='__main__':run()
