# SPDX-License-Identifier: Apache-2.0
from env35 import *
import compose,assemble,short_front
import chain,sum35
sys.path.insert(0,str(ROOT.parent/'o35_div2'))
import div2_scale_opt as div2
def front_both():
    def joined(c,retire):
        assert retire
        _,d,_=compose.div1_opt.build(c,True)
        v=list(range(16,22))
        p,flags=div2.div2_scale_clean(c,d,v,list(range(22,26)))
        return c,p,v,flags
    old=short_front.pair
    short_front.pair=joined
    try:out=short_front.build_front(True,True)
    finally:short_front.pair=old
    print('front',price(out[0]),flush=True)
    assert price(out[0])['products']==769.75 and len(out[0].free)==6
    return out
def make(name='two_div'):
    compose.opt_front=front_both
    sum35.run_rows=chain.run_rows
    return compose.build(name)
if __name__=='__main__':make()
