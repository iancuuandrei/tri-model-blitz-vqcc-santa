# SPDX-License-Identifier: Apache-2.0
"""Exact arithmetic at the updated sixth-row scale interface. Preserve the
ordinary marker-free quotient and use the incoming phase before scale recovery."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research'))
from common import *
sys.path.insert(0,str(BASE/'work/key12'))
from core import ONE,K
from numeric import M,main,reference
from norm_root import SMALL_N
from angles import fit
from idle import TAPS,adjusted
from folded import correction
from exception import offset
from router import observable
from time_span import Lin,pack
from functools import lru_cache
import inspect
F32=BASE/'council_01/chair'
def dump(tag,res):
    res.update(source_sha=sha(__file__),rss_bytes=check_rss())
    f=F32/(tag+'.json');assert not f.exists()
    f.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(tag,sha(f),flush=True)
def ridecode(kind):
    if kind=='delta2':return (6,7)
    if kind=='swap':return (7,6)
    return (7,7)
def front(x,kind='swap',loc=6,mask=0):
    k,n,q,dr=M.norm_root(x)
    for i,c in enumerate(SMALL_N,1):n[x==i]=c;k[x==i]=8
    q,dr=M.norm_root(n)[2:]
    g=(k>=8).astype(I);k0=np.where(k==8,ridecode(kind)[0],np.where(k==9,ridecode(kind)[1],k))
    # j=6 injection = 4*(1-2*L3) in 2^-5 units. Earlier rows agree bit for bit.
    s,V=M.div1(q,dr,6)
    v=V+4*g*(1-2*(1^s[4]^s[5]))
    v=M._wrap(v,14)
    s[7]=(v<0).astype(I)
    root=(q<<7)+sum((1-s[j])<<(7-j)for j in range(1,8))
    # The first seven complemented root digits also form the dividend prefix.
    D=-((root>>6)&1)*64+(~root&63)
    v+=((s[6]^s[4])<<1)+(s[6]^s[5])
    for j in range(7,18):
        p=j-4;jneg=v<0
        a=root>>(p-1)&1;b=root>>(p-2)&1
        cin=a if j>15 else np.where(jneg==s[6],b,a)
        v=M._wrap(v+(jneg.astype(I)*2-1)*((root>>p)+cin),20-j)
        D=D*2+(v<0)
    P=M.quotient(M.div2(q,D)[0])[1]
    u=2*P+correction()[(P>>7)+2048];assert np.all((u^P)>=0)and np.min(u)>=-524288 and np.max(u)<524288
    assert 'k'not in TAPS
    y,r=adjusted(q,u,k0)
    w=observable(y,k)
    w=(w&~1)|((y^k0^(k0>>1))&1)
    o=offset(x);o[x==4]=0
    return dict(x=x,k=k,q=q,P=P,D=D,U=u,y=y,r=r,W=w,oct=o,stored=k0)
def errs(R,W=None,d=None):
    if W is None:W=R['W']
    x=R['x'];V,T=reference(x)
    if d is None:d=fit()['delta']
    p=(W.astype(U)<<28)+(R['oct'].astype(U)<<61)
    for j,m in enumerate(d):p+=(((W.astype(I)>>j)&1)*m).astype(U)
    return (p-V).view(I),T
def trial():
    x=np.arange(1,1024);s=front(x)
    m=fit()['margin'];e,t=errs(s)
    bad=np.flatnonzero(t-np.abs(e)<m)
    k=s['k'];w=s['W']
    obs=[]
    for i in bad:
        alt=[]
        for j in range(13):
            A,_=errs(s,w^(1<<j))
            if t[i]-abs(A[i])>=m:alt.append(j)
        mod=1<<(int(k[i])+28)
        a={f:int(v[i])for f,v in s.items()}
        a.update(needed=-int(e[i])/mod,tol=int(t[i])/mod,single=alt)
        obs.append(a)
        print(a['x'],a['k'],a['D'],a['P'],a['y']&15,round(a['needed'],3),round(a['tol'],3),alt,flush=True)
    for j in range(7,13):
        b,_=errs(s,w^(1<<j))
        print(j,[(i,int(np.sum((k==i)&(t-np.abs(b)>=m))))for i in [6,7,8,9]])
    dump('ride',dict(kind='swap',rows=obs,margin=m,classes=[int((k==j).sum())for j in range(6,10)]))
if __name__=='__main__':trial()
