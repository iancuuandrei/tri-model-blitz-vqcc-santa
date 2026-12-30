# SPDX-License-Identifier: Apache-2.0
"""Counterexamples to early truncation of the folded sum. Move equal-weight
terms across the physical overflow boundary and check all signed quotients."""
from common import *
def search():
    t=np.arange(-2048,2048)
    Z=[None]+[(t>>(12-i))&1 for i in range(1,13)]
    def weight(k,j):return Z[k]^Z[12-k-j]^int(k!=1)
    def maj(a,b,c):return (a&b)^(a&c)^(b&c)
    a,b,c=[Z[i]^Z[13-i]^1 for i in [4,5,3]]
    d,e,f=[Z[i]^Z[13-i]^int(i!=1) for i in [6,2,1]]
    ca=maj(a,b,c);cb=maj(d,e,f);cc=maj(a^b^c,d^e^f,Z[1])
    c4=1^((1^a^b^c^d^e^f)&(Z[2]^Z[3]^Z[1]^1))
    s=Z[1];A=Z[2]^s;B=Z[3]^s;D=Z[4]^s
    last=weight(5,0)+2*weight(5,1)+(A*D^s)+2*(A*B^s)+4*(1-s)+8
    n=last+32+sum(weight(i,j)<<j for i in [3,4]for j in range(12-2*i))+ca+c4
    sys.path.insert(0,str(BASE/'work/key13'))
    from folded import correction
    u=2*(t*128)+correction()
    top=np.clip((524287-u)//2,-1,127)
    # Only nonnegative bins may reach the upper edge. For negative bins
    # and empty lower boundary intervals use the larger conservative set.
    frag=np.where(top>=0,n+top,0)
    print('maxima',frag.max(),[(int(t[j]),int(n[j]),int(last[j]),int(ca[j]),int(c4[j]))for j in np.flatnonzero(frag>=256)][:15])
    K=[]
    for i in range(3,6):
        for j in range(12-2*i):
            for b0 in (1,2):
                dif=frag+((weight(b0,j)-weight(i,j))<<j)
                K.append((int(dif.max()),int(np.maximum(0,dif-255).sum()),i,b0,j,[(int(t[a]),int(dif[a]))for a in np.flatnonzero(dif>=256)[:5]]))
    for old,b0 in [(ca,3),(c4,4)]:
        for new,b1 in [(cc,1),(cb,2)]:
            dif=frag+new-old
            K.append((int(dif.max()),int(np.maximum(0,dif-255).sum()),b0,b1,-1,[(int(t[a]),int(dif[a]))for a in np.flatnonzero(dif>=256)[:5]]))
    print(sorted(K)[0:12],K[-4:])
    write('aliascols2',dict(maximum=int(frag.max()),count=int((frag>=256).sum()),cases=[int(t[j])for j in np.flatnonzero(frag>=256)],shuffles=sorted(K)))
if __name__=='__main__':search()
