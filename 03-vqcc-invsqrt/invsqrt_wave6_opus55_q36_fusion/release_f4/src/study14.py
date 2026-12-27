# SPDX-License-Identifier: Apache-2.0
"""Optional full 14/5 phase fit, reachable carry check and circuit build."""
import json
from core import ROOT,np,Tape,K
from screen import Chart
from survey import evaluate,exact,pieces
from precision14 import correction,low_words

def run():
    t=Chart('root')
    p0=t.p.copy()
    p0[:255]^=np.array([0,1,3,2],dtype=np.int32)[t.k[:255]-7]
    h=correction()
    assert np.array_equal(h,exact(5,-2,14))
    cfg=evaluate(t,h)
    assert not cfg['rejected'] and cfg['margin']>0
    cfg.update(precision14=True,codes=list(cfg['codes']))
    print('14/5 full fit',cfg['margin'],cfg['charge'],flush=True)
    (ROOT/'tmp'/'fit14.json').write_text(json.dumps(cfg,indent=2))
    _,_,pair,_,l,_,cube=pieces(5)
    w5=pair(5,7)+2*pair(5,6)
    w4=sum(pair(4,8-i)<<i for i in range(4))
    w3=sum(pair(3,9-i)<<i for i in range(6))
    partial=2*(p0&127)+(2*w5+cube+24+2*w4+l[3]+l[4]+64+2*w3+l[2]+l[5])[(p0>>7)+2048]
    assert partial.min()>=0 and partial.max()<512
    print('Accumulator before extending',partial.max(),partial.max()>>1,partial.argmax()+1)
    del partial
    p0=np.unique(p0)
    c=Tape(36);c.alloc(7);c.tag('FIVE')
    T,L,C=low_words(c,list(range(19)))
    for i in range(0,len(p0),32768):
        p=p0[i:i+32768].astype(np.int64)
        sim=K.Sim(len(p),36)
        sim.set_word(range(19),p)
        sim.run(c.ops)
        u=2*(p&127)+h[(p>>7)+2048]
        assert not sim.q[L[0]].any()
        assert np.array_equal((u>>1)&511,sim.get_word(L[1:]+C))
    print('14/5 reachable quotient count',len(p0),flush=True)
    import oracle
    oracle.config=lambda variant:cfg
    from build import build
    build('experiment14')
    # Materialize the product feeding the quarter-turn. Replacing the
    # three T gates by this CCX raises the combined cost by 0.25.
    cfg['one_direct_t']=True
    build('experiment14_single')
if __name__=='__main__':run()
