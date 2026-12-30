# SPDX-License-Identifier: Apache-2.0
"""Search signed encodings on actual k=5..9 terminal states at residue zero."""
from rotation import *
from time_span import Lin,pack
from itertools import product,combinations
def signals(n='key12'):
 t=get(n,1)[:4095]
 k=t['k'].astype(I);y=t['W'].astype(I)>>k
 assert k.min()==5 and k.max()==9
 a=k&1;b=(k>>1)&1;l=((k+3)>>2)&1;h=k>=5
 U,V,X,Y,Q=[(y>>j)&1 for j in range(20,25)]
 X^=U;Y^=V;U^=(1^b)&X;V^=(1^b^a)&Y
 U,V=np.where(a,V,U),np.where(a,U,V)
 Y^=U;Q,Y=np.where(l,Y,Q),np.where(l,Q,Y);Y^=U
 V,Q=np.where(b,Q,V),np.where(b,V,Q)
 e=a^b^l
 H=(t['W'].astype(I)>>30)&7
 xx=[e,b,U,V,Q,l,X,Y]
 return xx,H
def select(cols,H):
 key=sum(v<<j for j,v in enumerate(cols));x,j,r=np.unique(key,return_index=True,return_inverse=True)
 assert np.array_equal(H[j][r],H)
 return x,H[j]
def enc(H,flags=0):
 X=H&1;Y=(H>>1)&1;Z=(H>>2)&1
 t=Y&Z;u=t&X
 c=[X^t,Y^Z^u,Y^t^u,Z]
 for i,v in enumerate((1,3,5,7,4)):
    if (flags>>i)&1:
        for j in ((2,3)if v in (1,7)else (0,1)if v!=4 else (0,1,2,3)):
            c[j]^=H==v
 o=c[0]-c[1]+3*c[2]-3*c[3];assert np.all((o&7)==H)
 z=(H-o)//8;assert np.all((z==0)|(z==1))
 return c+[z]
def anf(x,t,n):
 h=Lin(0,True)
 for d in range(n+1):
    for g in combinations(range(n),d):
        p=sum(1<<j for j in g)
        h.add(pack((x&p)==p),g)
    v=h.answer(pack(t))
    if v!=None:return d,v
def run():
 xx,H=signals()
 for n in range(5,9):
    x,y=select(xx[:n],H)
    v=enc(y)
    print(n,len(x),[(anf(x,t,n)[0],len(anf(x,t,n)[1]))for t in v],flush=True)
    if n==5:
        print(list(zip(x.tolist(),y.tolist())))
        e,b,u,v,q=[(x>>j)&1 for j in range(5)]
        c=enc(y)
        print('P0',np.sum(c[0]!= (u^(e&(1^u^b))^(b&v)^((1^e)&(1^b)&v&q))))
        print('N0',np.sum(c[1]!=(b^((1^e)&v)^((1^e)&(1^b)&q)^((1^e)&b&u&v)^((1^e)&(1^b)&u&v&q))))
        for j in [1,3,5,7,4]:
            print(j,((y==j).sum()))
        opts=[]
        for r in range(32):
            out=enc(y,r)
            levels=[anf(x,t,5)[0]for t in out]
            opts.append((sum(levels),r,levels))
        print(sorted(opts)[:8])
if __name__=='__main__':run()
