# SPDX-License-Identifier: Apache-2.0
"""Independent all-integer recurrence for the emitted gate path."""
import numpy as np
from front import words as input_words
from lift import config,evaluate
from model import main
from router import observable

def words(x,name):
    sp=config(name)
    k,q,P=input_words(x,sp['s'])
    codes=np.array(sp['code'])[np.maximum(0,k-7)]
    if not sp.get('postfold'):P^=codes
    U=evaluate(P,sp)
    if sp.get('postfold'):U^=codes
    y,r=main(q*2+1,sp['s'][0],U,mode=sp['mode'])
    return k,q,P,U,y,r

def phase(y,k,coef):
    if coef.get('mode')==4:v=base=observable(y,k)
    else:
        w=y<<k;v=w|(w>>26);base=w+((w>>26)&~127)
    result=(base.astype(np.uint64)<<28)+np.uint64(coef['bias']%(1<<64))
    for j,d in enumerate(coef['delta']):
        result+=(((v>>j)&1)*d).astype(np.uint64)
    return result
