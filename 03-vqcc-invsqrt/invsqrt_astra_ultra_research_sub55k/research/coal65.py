# SPDX-License-Identifier: Apache-2.0
from recover65 import *
import struct
def bases():
    Y,A,B,M,T=table()
    order=[64]+[1<<i for i in range(6)]+[i for i in range(1,128) if i.bit_count()>1]
    obs={i+64*h:(T[h]>>i)&1 for i in range(64) for h in range(2) if M[h]>>i&1}
    out=[]
    for d in order:
        top=d.bit_length()-1
        coord=[j for j in range(7) if j!=top]
        v=[[0,0],[0,0]]
        for x,t in obs.items():
            w=(x>>top)&1
            g=x^(d*w)
            j=sum(((g>>k)&1)<<i for i,k in enumerate(coord))
            v[w][0]|=1<<j;v[w][1]|=int(t)<<j
        out.append((d,top,coord,v))
    return out
def prepare(start=0,end=2):
    Q=bases()
    flat=[z for d,k,c,v in Q for z in v]
    f=BASE/f'scratch/rc{start}_{end}.bin'
    with f.open('xb') as m:
        for a,b in flat[start:end]:m.write(struct.pack('<QQ',a,b))
    print(start,end)
def rows(t=0):
    d,b,cc,V=bases()[t//2]
    return V[t%2]+V[(t%2)^1]
def inspect(t=0):
    f=BASE/f'scratch/rc{t}.txt'
    from collections import Counter
    groups=Counter()
    for x in f.read_text().splitlines():
        p,i,j,u,v=map(int,x.split())
        groups[t+p]+=1
    print(groups.most_common(12))
if __name__=='__main__':prepare(*map(int,sys.argv[1:]))
