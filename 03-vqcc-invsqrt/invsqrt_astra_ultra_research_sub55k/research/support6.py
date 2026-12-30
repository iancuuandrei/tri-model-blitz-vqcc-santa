# SPDX-License-Identifier: Apache-2.0
from recover65 import *
from lift_joint import eqns
from cube_base import variant
from collections import Counter
import itertools
def support():
    p=np.unique(get()['P']).astype(I);t=p>>7;u=2*p+variant(6)[t+2048]
    c=(u>>8)-t;R=(u>>8);z=(R^(R>>20))>>6
    code=z|(c&1)<<5|((u>>7&1)<<6);idx,s,iv=np.unique(code,return_index=True,return_inverse=True)
    J=c[s];H=[pack((-J>>k)&1)for k in (2,3)];X=[pack((idx>>j)&1) for j in range(7)]
    x0,x1,x2,x3,x4,x6,ss=X
    a=(x0^x1)&(x3^ss);b=(x1^x2)&(x4^a);d=(x2^x6)&(x1^x2^a)
    e=(x2^x3^ss^x6^a^b)&(x1^x2^x6^d)
    c1=pack(J>>1&1)
    return J,H,X,[a,b,d,e],c1
def test():
    J,H,X,Y,c1=support()
    data=[]
    for extra in [[],Y[:3],Y]:
        XX=X+[c1]+extra
        z=list(eqns(len(J),XX,H+[H[0]^H[1]]))
        print(len(XX),Counter(j for j,*_ in z),z[:3])
        Z=XX+[H[1]];r=list(eqns(len(J),Z,[H[0]]));print('if h1',r[:3])
        data.append(dict(extra=len(extra),low_high_xor=z,known_high=r))
    write('support6',dict(rows=len(J),cases=data))
if __name__=='__main__':test()
