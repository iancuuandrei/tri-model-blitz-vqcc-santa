# SPDX-License-Identifier: Apache-2.0
"""Search seed-controlled bases for the 255-input scale discriminator."""
from oracle import words
from rare import cols
from logic import factors
from rankfit import pick
import random, numpy as np
from itertools import combinations
def run():
    k,q,P,u,y,r=words(np.arange(1,256,dtype=np.int64),'root')
    post=cols(y,25)+cols(q-128,3)+cols(r,2)
    goal=(k>=8).astype(int)
    rng=random.Random(243520)
    perm=list(range(30));best=999
    for i in range(2500):
        rng.shuffle(perm)
        result=pick(post,goal,perm)
        if result is None:continue
        n=len(factors(result[1])[1])
        if n<best:
            best=n
            print('cost',best,'idx',i,'basis',perm,flush=True)
            if best<=8:break
if __name__=='__main__':run()
