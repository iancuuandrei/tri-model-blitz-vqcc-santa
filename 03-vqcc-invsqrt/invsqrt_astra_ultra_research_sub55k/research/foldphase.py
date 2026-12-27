# SPDX-License-Identifier: Apache-2.0
"""Exact experiments with signed coarse digits and fine rotations on a binary grid.
No tripling of a word is performed. Relative accuracy allows a fine perturbation when H != 0.
"""
from angle_lp import *
def signed_pair(H):
    x=H&1;y=(H>>1)&1;z=(H>>2)&1
    t=y&z;u=t&x
    # D0 = P0 - N0, D1 = P1 - N1. H=D0+3D1+8*z.
    p0=x^t;n0=y^z^u;p1=y^t^u;n1=z
    assert np.all(p0-n0+3*(p1-n1)+8*z==H)
    return p0,n0,p1,n1,z
def pattern(W,k,Y,mode='obs',flips=0):
    H=(W>>30)&7
    a,b,c,d,z=signed_pair(H)
    small=(k<5)
    F0=W&1
    F1=(W>>1)&1
    if mode=='inflight':
        kc=np.minimum(k,7)
        F0=(Y^kc^(kc>>1))&1
    elif mode=='exact':
        F0=(Y<<k)&1;F1=(Y<<k)>>1&1
    elif mode=='raw':
        F0=Y&1;F1=(Y>>1)&1
    elif mode=='raw2':
        F0=Y&1;F1=(Y>>(1^(k&1)))&1
    elif mode=='near':
        F0=(Y^k^(k>>1))&1;F1=(Y>>(1^(k&1)))&1
    # Override the common fine contribution on cells with a coarse digit of zero.
    f0=(F0&small)^(((flips>>0)&1)&(H==3))^(((flips>>1)&1)&(H==5))
    f1=(F1&small)^(((flips>>2)&1)&(H==1))^(((flips>>3)&1)&(H==7))
    return (a^f0,b^f0,c^f1,d^f1,z)
def rows(data,mode='obs',flips=0):
    W=data['W'].view(I);k=data['k'].astype(I);Y=data['Y'].astype(I)
    a,b,c,d,z=pattern(W,k,Y,mode,flips)
    F=(W>>2)&((1<<28)-1)
    F |= a<<28;F |= b<<29;F |= c<<30;F |= d<<31
    # exact coarse contribution unchanged. Fine angles are carried by the negative digits.
    err=(b+2*d-(W&3))*SCALE
    return F,err
def assemble(data,mode,flips):
    e,t=base_errors(data)
    W=np.empty(N,U)
    for i in range(0,N,65536):
        s=slice(i,i+65536)
        F,a=rows(data[s],mode,flips)
        W[s]=F;e[s]+=a
    return W,e,t
def evaluate(mode,flips):
    data=get()
    e,t=base_errors(data);s=critical(data,e,t,120);del e,t
    W,e,t=assemble(data,mode,flips)
    z=full_fit(W,e,t,32,s)
    z.update(mode=mode,flips=flips,charge=price(z['min_margin'],32,2),gross=236.101016522108-price(z['min_margin'],32,2))
    print(mode,flips,z['min_margin'],z['failures'],z['gross'],flush=True)
    return z
def run():
    data=get()
    assert np.all((data['W'][data['k']<5]>>30)==0)
    out={}
    for mode in ('inflight','near','obs','raw2','exact'):
        out[mode]=evaluate(mode,0)
    write('fold_inputs',dict(signed=out))
if __name__=='__main__':run()
