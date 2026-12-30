# SPDX-License-Identifier: Apache-2.0
"""A B0 variant for the planted high-only leader. Post-gauge sign wires
carry prescribed high functions. They are never used as initial controls."""
from compile94 import *
import leaderplant94 as lp
def zero(x,y,m,path):
    assert not x.any() and len(f.coeffs(x,y)[1])==m
    trials=[];best=None
    for split in (['87','555'] if m==20 else ['87']):
        gs=groups(x,y,m,split)
        for seed in range(94,103):
            try:
                ops,st=lp.assemble(x,y,gs,0,seed,False)
            except (ValueError,AssertionError):continue
            assert st['free_high']==8 and not st['checks']
            trials.append([split,seed,st['ccx']])
            if not best or (st['ccx'],len(ops))<(best[1]['ccx'],len(best[0])):best=ops,st,split
    assert best
    ops,st,split=best
    z=verify(ops,x,y,path)
    assert st['ccx']==z['ccx']
    z.update(k=0,m=m,split=split,W=st['W'],hi=st['hi'],low=st['lo'],seed=st['seed'],free_high=8,sign_outputs=5,
             trials=trials,method='direct high output B0',stages=st['stages'])
    return z
def main():
    out=[]
    for m in (20,18,16):
        _,y,c=fixture(m,True)
        z=zero(np.zeros_like(y),y,m,D/'synthetic'/f'B0_m{m}.json.gz')
        out.append(z)
        print(m,z['ccx'],z['hi'],z['W'],z['nq'],peak_rss(),flush=True)
    dump(D/'zero_synthetic.json',dict(rows=out,peak_host_bytes=peak_rss()))
if __name__=='__main__':main()

