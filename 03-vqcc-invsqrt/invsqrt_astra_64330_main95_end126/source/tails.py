# SPDX-License-Identifier: Apache-2.0
from screen import *
from probe import fit
from vendor import imodel as M
from oracle import config
from survey import pieces
def init(t):
    target=TEMP/'late.npz'
    if not target.exists():
        a=np.zeros((4,t.n),dtype=np.int32)
        for i in range(0,t.n,65536):
            ix=slice(i,min(i+65536,t.n))
            x=np.arange(ix.start+1,ix.stop+1,dtype=np.int64)
            k,n,q,dr=M.norm_root(x)
            ss,V=M.div1(q,dr,6)
            a[0,ix]=V
            a[1,ix]=sum((1-ss[j])<<(7-j) for j in range(1,8))
            z,r=M.div2(q,M.div2_dividend(M.div1(q,dr)[0],k*0),11)
            a[2,ix]=r
            a[3,ix]=z[11]
        np.savez(target,a=a)
    with np.load(target) as f:return f['a']
def compute(t,data,ops1,ops2):
    Q=t.q.astype(np.int32)
    V,p,r,z=data
    d=(Q<<1)+1
    if ops1!='skip':
        s6=1^(p>>1&1)
        V=V+((s6^(1^(p>>3&1)))<<1)+(s6^(1^(p>>2&1)))
        b=(Q<<6)|(p>>1)
        for j in range(7,18):
            s=V<0
            a,h=b>>(j-7)&1,b>>(j-6)&1
            g='b' if j==17 else ops1[j-7]
            c=np.where(s==s6,a,h) if g=='m' else a if g=='a' else h if g=='b' else s6
            V=M._wrap(V+(s.astype(np.int32)*2-1)*((b>>(j-5))+c),20-j)
            p=(p<<1)+(V>=0)
        D=(p^262143)-131072
        s={1:(D<0).astype(np.int32)}
        z1,r=M.div2(Q,D,11)
        z=z1[11]
        high=-(z1[1]<<18)+sum((1-z1[i])<<(19-i) for i in range(2,13))
    else:high=t.p0&~127
    v=r+(z^(Q&1))
    value=high.copy()
    for j,k in enumerate(ops2,2):
        s=v<0
        a,b=d>>(j-2)&1,d>>(j-1)&1
        z=(np.where(s,b,a) if k=='m' else a if k=='a' else b if k=='b' else s if k=='s' else 1-s)
        v=M._wrap(v+(s.astype(np.int32)*2-1)*((d>>j)+z),10-j)
        value+=(v>=0).astype(np.int32)<<(8-j)
    return value
def test():
    t=Chart('root')
    t.p0=t.p.copy()
    data=init(t)
    print('reference',np.sum(compute(t,data,'m'*10,'m'*7)!=t.p0),flush=True)
    assert np.array_equal(compute(t,data,'m'*10,'m'*7),t.p0)
    ops=[]
    for n in []:
        for x in 'ab':
            ops.append(('m'*10,'m'*n+x*(7-n)))
    for n in []:
        for x in 'ab':
            ops.append(('m'*10,'m'*n+x+'m'*(6-n)))
    for n in range(9,-1,-1):
        for x in 'ab':
            ops.append(('m'*n+x+'m'*(9-n),'m'*7))
    for one,two in dict.fromkeys(ops):
        t.p[:]=compute(t,data,one,two);t.raw=t.p[:255].copy()
        print('case',one,two,int(np.sum(t.p!=t.p0)),int(np.abs(t.p-t.p0).max()),flush=True)
        for bias in (-3,-4):
            h=spec(8,13,4,bias,0)
            r=fit(t,h,fmt=False)
            print(bias,r and (r.get('charge'),int(r['bound'])),flush=True)
if __name__=='__main__':test()
