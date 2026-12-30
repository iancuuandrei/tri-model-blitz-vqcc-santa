# SPDX-License-Identifier: Apache-2.0
from anchor36 import *
def closure(rows,allrows,free):
    b=list(rows)
    while True:
        r=extend(b,free+[a&c for a,c in combinations(b,2)])
        d=matrix(r)
        fp=[];D={}
        for i,v in enumerate(allrows):
            x,t=reduce_by(d,v)
            u,t0=reduce_by(D,x)
            if u:D[u.bit_length()-1]=u,t0^(1<<i)
            else:fp.append(ls(allrows,t0^(1<<i)))
        y=extend(b,fp)
        if len(y)==len(b):return b
        b=y
def survey():
    data=Counter();seen=set()
    for w,order,plan,(a,b,g),cur,req in ends('--fast' in sys.argv):
        pre=cur+[g];key=canonical(pre),canonical(req)
        if key in seen:continue
        seen.add(key)
        U=closure(Y,pre,powers(X))
        h=len(U);data[h]+=1
        if h>=12:
            for new in hypers(cur,req,g):
                if len(closure(Y,new,powers(X)))==12:
                    print('VERIFIED hit!',data)
                    return
    print('VERIFIED',data)
if __name__=='__main__':survey()
