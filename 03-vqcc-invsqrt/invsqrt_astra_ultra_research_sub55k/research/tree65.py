# SPDX-License-Identifier: Apache-2.0
"""Search the complete one-product pre-DIV2 class indicator space at the current encoding."""
from common import *
import struct,itertools
sys.path.insert(0,str(BASE/'work/cube3'))
from exception import adjust_pre_div2
from scale import PRE_FI,PRE_STUMP_H0,PRE_STUMP_H1
from prefix import solve
def pack(a):return int.from_bytes(np.packbits(a,bitorder="little"),"little")
def par(X,m):
    r=0
    while m:
        u=m&-m;r^=X[u.bit_length()-1];m^=u
    return r
def affine(X,S,m):return par(X,m)&S
def pre():
    x=np.arange(1,256,dtype=I)
    k,q,p,d,orig=adjust_pre_div2(x)
    w=(d&((1<<18)-1))|((q&127)<<18)
    C=[(1<<255)-1]+[pack((w>>i)&1) for i in range(25)]
    goal=pack((orig==9).astype('u1'))
    a,b,c=PRE_FI
    H=par(C,a)^(par(C,b)&par(C,c))
    M=(1<<63)-1
    assert H&M==M^goal and goal==(4095<<3)
    return C,M,goal
def columns(t):
    C,M,g=pre()
    Z=C[:];b=C[0]^C[18];carry=C[9]^b
    for i in range(t):
        p=C[10+i]^b;v=C[19+i]
        carry^=(carry^p)&(carry^v)
        Z.append(carry)
    return Z
def setup(name):
    C,M,g=pre()
    h=par(C,PRE_FI[0])^(par(C,PRE_FI[1])&par(C,PRE_FI[2]))
    print(name,g,M,h.bit_count(),len(C))
    out=BASE/'scratch'/('tree65_'+name+'.bin')
    assert not out.exists()
    out.write_bytes(b''.join(v.to_bytes(32,'little') for v in columns(int(name[1:]))))
if __name__=='__main__':setup(sys.argv[1])
