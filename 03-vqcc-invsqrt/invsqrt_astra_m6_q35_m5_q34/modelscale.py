# SPDX-License-Identifier: Apache-2.0
from front import words
from lift import config,evaluate as correction
from model import main
from scale import *
def rare_signals(spec):
    m=spec['s'][0]
    x=np.arange(1,256,dtype=np.int64)
    k,q,P=words(x,spec['s'])
    P^=np.array(spec['code'])[k-7]
    U=correction(P,spec)
    y,r=main(2*q+1,m,U,mode=spec['mode'])
    v=q-(1<<m)
    pre=cols(P,26-m)+cols(v,m)
    post=cols(y,25)+cols(v,m-4)+cols(r,2)
    a=(k>=8)&(k!=9)
    b=(k>=8)&(k!=10)
    r0=[synth(pre,f.astype(int)) for f in (a,b)]
    r1=synth(post,(k>=8).astype(int))
    r2=[synth([w[:63] for w in post],f[:63].astype(int)) for f in (a,b)]
    for extra,_ in [*r0,r1,*r2]:assert not extra
    return r0,r1,r2

if __name__=='__main__':
    for name in ['6162_81','5162_71','6052_71']:
        try:
            r=rare_signals(config(name))
            print(name,[cost(p) for p in (r[0],[r[1]],r[2])])
        except:
            import traceback;traceback.print_exc()

