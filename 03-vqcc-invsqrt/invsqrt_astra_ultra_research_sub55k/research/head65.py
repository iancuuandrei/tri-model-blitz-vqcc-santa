# SPDX-License-Identifier: Apache-2.0
"""Explore smaller reversible coordinate changes for the leading four MAIN rows."""
from common import *
from itertools import combinations
sys.path.insert(0,str(BASE/'work/key4'))
from prefix import solve,compact,anf
from time_span import pack
def cells(cut=12):
    n=2**(20-cut);a=np.arange(128*n,dtype=I)
    v=a//n;d=257+2*v;u=(a%n-(n//2))<<cut
    good=(u<=(1<<27)//(d-1)+16)&(u+((1<<cut)-1)>=-(1<<27)//(d+1)-16)
    v,d,u=v[good],d[good],u[good]
    acc=(1<<27)+u;ys={};a={}
    for t in range(18,cut-1,-1):
        a[t]=acc.copy()
        ys[t]=(acc>=0).astype(I)
        acc-=np.where(acc>=0,d<<t,-(d<<t))
    return v,u,a,ys
def frame(tt,v,u,a,s):
    prev=s[tt+1]
    z=(prev^s[tt]) if tt>13 else prev
    X={f'v{j}':v>>j&1 for j in range(6,-1,-1)}
    for i in range(23,tt-1,-1):X['r'+str(i)]=(a[tt]>>i&1)^(prev if i!=23 else 0)
    return X,z
def projects(X,z):
    keys=list(X);ret=[]
    for cols in [keys,keys[:4]+keys[7:],keys[:5]+keys[7:],keys[:6]+keys[7:],keys[2:],keys[1:],keys[:4]+keys[7:8]]:
        T=[X[k]for k in cols];A=anf(T,z,3);A0=compact(T,z)
        if A is not None:
            e=[[cols[j] for j in b]for b in A];n=max(len(b)for b in e)
            ret.append(dict(variables=cols,degree=n,expression=e))
        else:
            ret.append(dict(variables=cols,degree='>=4' if A0 else 'undefined'))
    return ret
def assess():
    v,u,a,s=cells(13);res={}
    for t in (16,15,14,13):
        X,z=frame(t,v,u,a,s)
        rows=projects(X,z)
        res[t]=rows
        print(t,'degrees',[w['degree'] for w in rows],str(rows[0].get('expression',[]))[:270])
    write('head65',dict(bins=len(v),cases=res))
if __name__=='__main__':assess()
