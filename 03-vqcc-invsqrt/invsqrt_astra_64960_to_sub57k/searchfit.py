# SPDX-License-Identifier: Apache-2.0
"""All-domain integer phase fitting for exact binary tokens and complement choices."""
import os,math,numpy as np,json
from pathlib import Path
from scipy.optimize import linprog
from numeric import reference,frontend,main
from delta import model
from hsearch import spec
ROOT=Path(__file__).resolve().parent
TEMP=ROOT/'tmp'
N=3133452
def data(tag):
    TEMP.mkdir(exist_ok=True)
    file=TEMP/(tag+'.npz')
    if not file.exists():
        k=np.empty(N,np.int8);q=np.empty(N,np.int16);p=np.empty(N,np.int32)
        for i in range(0,N,125000):
            x=np.arange(i+1,min(i+125000,N)+1,dtype=np.int64)
            if tag=='root': a,b,c=frontend(x)
            else: a,b,_,c=model(x,int(tag[0]),int(tag[1]),int(tag[2]))
            w=slice(i,i+len(x))
            k[w],q[w],p[w]=a,b,c
        np.savez(file,k=k,q=q,p=p)
    ref=TEMP/'ref.npz'
    if not ref.exists():
        tar=np.empty(N,np.uint64);tol=np.empty(N,np.int64)
        for i in range(0,N,125000):
            x=np.arange(i+1,min(i+125000,N)+1,dtype=np.int64)
            w=slice(i,i+len(x))
            tar[w],tol[w]=reference(x)
        np.savez(ref,tar=tar,tol=tol)
    with np.load(file) as h,np.load(ref) as f:return h['k'],h['q'],h['p'],f['tar'],f['tol']

def words(q,u):
    y=np.empty(len(q),np.int64)
    for i in range(0,len(q),150000):
        z=slice(i,i+150000)
        y[z]=main(q[z].astype(np.int64),u[z].astype(np.int64))[0]
    return y

def corr(p,tag,kind='ideal',cut=8,depth=13,clock=5,bias=0):
    p=p.astype(np.int64)
    if kind=='ideal':
        a=(p+.5)/2**25
        return np.rint(1+(2**27)*a*a*(.375+a*(.3125+a*.2734375))).astype(np.int64)+bias
    if tag=='root': return spec(cut,depth,clock,bias,0)[(p>>(cut-1))+(1<<(19-cut))]
    t=np.arange(-(1<<(19-cut)),1<<(19-cut))
    z=lambda j: (t<0).astype(np.int64) if j==1 else (~t>>(20-cut-j))&1
    s=3072<<max(0,depth-12)
    for i in range(1,21-cut):
        for j in range(i+1,21-cut):
            if i+j<=depth: s-=3*(z(i)^z(j))<<(depth-i-j)
    mid=sum((1-2*z(j))*2.**(18-j) for j in range(1,clock+1))
    cb=2.5*mid**3/2.**51
    sc=2.**(depth-12)
    h=np.floor(s/sc+cb+bias+.5).astype(np.int64)
    if kind=='parity': h^=(h^t)&1
    return h[(p>>(cut-1))+(1<<(19-cut))]

def charge(n,m):
    return n/4*(.56*math.log2(2**64*n/(math.pi*m))+5.3) if m>0 else None

def eval_bits(w,d):
    out=np.zeros(len(w),np.int64)
    for i in range(0,len(d),11):
        lens=min(11,len(d)-i)
        tbl=np.array([0],np.int64)
        for v in d[i:i+lens]:tbl=np.r_[tbl,tbl+v]
        out+=tbl[(w>>i)&((1<<lens)-1)]
    return out

def fit(w,tar,tol,drop=0,mask=None,offset=0,seed=(),early=True):
    # w is the exact unsigned 36-bit word. Each rotation nominally has
    # angle 2**(28+j). Complemented bits use the negative of that angle.
    n=33-drop
    wm=w>>drop
    e=(((wm.astype(np.uint64)<<(28+drop))-tar)).view(np.int64)+offset
    assert np.abs(e).max()<2**46, int(np.abs(e).max())
    cols=n+int(mask is None)
    if mask is None: m=np.zeros(n,np.int64)
    else:
        m=np.array([(mask>>i)&1 for i in range(n)],np.int64)
        bias=((mask+(1<<(n-1)))%(1<<n)-(1<<(n-1)))<<(28+drop)
        e-=bias
    rank=tol-np.abs(e)
    cuts=set(np.argpartition(rank,300)[:300].tolist())|set(range(256))|set(seed)
    cuts.update(np.linspace(0,len(w)-1,150,dtype=int).tolist())
    for iteration in range(60):
        ix=np.array(sorted(cuts))
        a=((wm[ix,None]>>np.arange(n))&1)-m
        if mask is None:a=np.column_stack([a,np.ones(len(ix))])
        a=np.vstack([a,-a]);b=np.r_[tol[ix]-e[ix],tol[ix]+e[ix]]
        result=linprog(np.r_[np.zeros(cols),-1.0],A_ub=np.column_stack([a,np.ones(len(a))]),b_ub=b/2**26,bounds=(None,None),method='highs-ds')
        assert result.success,result.message
        bound=-result.fun*2**26
        if early and bound< -50:
            return dict(bound=bound,rejected=True,steps=iteration+1),ix
        d=np.rint(result.x[:-1]*2**26).astype(np.int64)
        err=e+eval_bits(wm,d[:n])+(d[-1] if mask is None else -int(m@d))
        slack=tol-np.abs(err)
        j=slack.argmin();margin=int(slack[j])
        if margin>=bound-48:
            return dict(rejected=margin<=0,charge=charge(n,margin),rotations=n,margin=margin,bound=bound,
                        steps=iteration+1,mask=mask,freebias=int(d[-1]) if mask is None else None,
                        delta=d[:n].tolist(),worst_x=int(j+1),failures=int((slack<0).sum())),ix
        bad=np.flatnonzero(slack<bound-48)
        if len(bad)>150: bad=bad[np.argpartition(slack[bad],149)[:150]]
        cuts.update(bad.tolist())
    raise RuntimeError('cut limit')

def scan(tag):
    k,q,p,tar,tol=data(tag)
    print(tag,int(p.min()),int(p.max()),flush=True)
    if tag=='root':p[:255]^=np.array([0,1,3,2])[k[:255]-7]
    cfgs=[('parity',8,13,4,-5),('parity',9,13,4,-5)] if tag=='root' else [('ideal',8,13,5,0),('parity',8,14,6,-1),('parity',7,14,6,-1)]
    for cfg in cfgs:
        u=p*2+corr(p,tag,*cfg)
        wrap=np.count_nonzero((u< -524288)|(u>524287))
        print(tag,cfg,'wrap',wrap,u.min(),u.max(),flush=True)
        y=words(q,np.clip(u,-524288,524287))
        w=y<<k
        for drop in (1,0):
            r,_=fit(w,tar,tol,drop=drop)
            print(tag,cfg,drop,{a:b for a,b in r.items() if a!='delta'},flush=True)

if __name__=='__main__':
    import sys
    for tag in sys.argv[1:]: scan(tag)

