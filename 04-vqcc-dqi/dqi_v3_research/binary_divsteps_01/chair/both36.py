# SPDX-License-Identifier: Apache-2.0
from tail36 import *
def both():
    for ix,w in enumerate(narrow()):
        pairs,out,sig,_=shortened(w)
        (peak,order,s),state,n=graph(pairs,out)
        for k in range(6,16):
            rem=[ls(sig,x) for x in state((1<<k)-1)]
            suffix=rem+sig[6+k:]
            vs=[];zs={};prev=[]
            for j in range(1,6):
                q=list(X)+[__import__('functools').reduce(int.__and__,cs) for r in range(1,j+1) for cs in combinations(Y,r)]
                vs.append(len(q)+len(suffix)-len(pivots(q+suffix)) if j<5 else len(suffix))
            print(ix,k,len(rem),len(suffix),vs,len(paychain(Y,suffix)[0]))
if __name__=='__main__':both()
