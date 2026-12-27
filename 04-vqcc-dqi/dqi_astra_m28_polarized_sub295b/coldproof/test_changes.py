# SPDX-License-Identifier: Apache-2.0
"""Independent Boolean exhaustions, with all possible HMR outcomes."""
from itertools import product
def controls():
    tested=0
    for d0,d1,D0,s,e,n,mask,measure in product([0,1],repeat=8):
        old=((d0|d1)==0,(d0|D0)==0, (d0==0)^((d0|D0)==0))
        v=d0==0
        Cw=(1-v | D0)==0
        assert old==((d0|d1)==0,Cw,v^Cw)
        assert mask*(s&(d0==0))==mask*((1-s|d0)==0)
        flag=n==0
        h=(1-flag|e)==0
        assert h==((n|e)==0) and (measure*h)^(measure*((n|e)==0))==0
        tested+=1
    # Cm enters F8 before the post-F9 permutations. Its old HMR correction
    # once d2,e2 are available cancels on the admitted unit branch.
    for d,e,scale,mask in product(range(8),range(8),range(1,8),[0,1]):
        from explore_inv import mul
        assert mask*((mul(d,scale)|mul(e,scale))==0)==mask*((d|e)==0)
        tested+=1
    print('PASS terminal Boolean cases',tested)
if __name__=='__main__':controls()

