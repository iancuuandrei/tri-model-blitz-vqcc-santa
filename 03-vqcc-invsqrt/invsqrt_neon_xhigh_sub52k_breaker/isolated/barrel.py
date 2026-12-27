# SPDX-License-Identifier: Apache-2.0
"""Generate and validate high-first binary pair shifts with structural zeros.
Run the two physical lanes independently. Every elementary gate moves a data
wire to an empty place when its stage is enabled.
"""
from core import Tape,K,ONE
import numpy as np
from itertools import permutations
def switches(order):
    for step in order:
        for i in reversed(range(11-step)):
            yield step,i,i+step
def emit(c,F,X,order=(8,4,2,1)):
    for stride,left,right in switches(order):
        for lane in (0,1):
            c.cswap(F[stride.bit_length()-1],X[2*left+lane],X[2*right+lane])
def check():
    for order in permutations((8,4,2,1)):
        c=Tape(36)
        c.tag('BARREL')
        f=c.alloc(4)
        emit(c,f,list(range(22)),order)
        rows=[(k,1<<i) for k in range(11) for i in range(22-2*k)]
        k,x=np.array(rows).T
        s=K.Sim(len(k),36)
        s.set_word(range(22),x)
        s.set_word(f,k)
        s.run(c.ops)
        assert np.array_equal(s.get_word(range(22)),x<<(2*k))
        s.run(c.mirror(c.ops))
        assert np.array_equal(s.get_word(range(22)),x)
        assert np.array_equal(s.get_word(f),k)
        print(order,len(rows),c.toffolis_exp(),c.toffolis_exp(c.mirror(c.ops)))
if __name__=='__main__':check()
