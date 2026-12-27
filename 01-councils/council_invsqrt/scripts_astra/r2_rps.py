from r2_encoder import quadratic,check
import numpy as np
from itertools import combinations
from pathlib import Path
import json
def factor(m,jmax,kind):
    # variable order d1..dm, s0, s1..sJ, r0. Both k passengers read via in-place xor.
    n=m+jmax+2
    z=np.arange(1<<n,dtype=np.int64)
    d=(1<<(m+1))+1+2*(z&((1<<m)-1))
    sn=lambda j:(z>>(m+j))&1
    r0=z>>(n-1)
    val=r0+2*d+(1-2*sn(0))*d
    for j in range(1,jmax+1):
        cin=(sn(1) if j==1 else 1-sn(2)) if kind=='a' and j<=2 else (d>>(j-1))&1
        val+=(1-2*sn(j))*((d>>j)+cin)
    fac=[]
    for j in (0,1):
        y=(val>>j)&1;anf=y.copy()
        for b in range(n):
            t=anf.reshape(-1,2,1<<b);t[:,1]^=t[:,0]
        pairs=list(combinations(range(n),2))
        u=sum(int(anf[t])<<i for i,t in enumerate([0]+[1<<b for b in range(n)]+[(1<<a)|(1<<b) for a,b in pairs]))
        f=quadratic(u,n,pairs)
        # Re-evaluate the ordinary data and every individual HMR sign coefficient.
        assert all(check(f,i)==q for i,q in enumerate(y.tolist()))
        fac.append(f)
    assert not fac[0][1] and fac[0][0]>>n==1
    return dict(vars=n,assignments=len(z),p0=fac[0],p1=fac[1],products=len(fac[1][1]))
def test44():
    # variables d_1...d_7, s_1...s_7, old r0. Actual #44 last update is even.
    n=15;z=np.arange(1<<n,dtype=np.int64)
    d=257+2*(z&127)
    s=lambda j:z>>(6+j)&1
    r=z>>14
    N=r+1
    for j in range(1,7):
        a=d>>(j-1)&1;b=d>>max(0,j-2)&1;sn=s(j)
        v=sn if j==1 else 1-sn if j==2 else np.where(sn==s(2),b,a) if j<=4 else a|(sn^s(2)^b) if j==5 else a
        N+=(1-2*sn)*((d>>j)+v)
    pre=r^1^s(1)^1^s(2)
    for j in range(1,7):pre^=d>>j&1
    for j in (3,4):
        a=d>>(j-1)&1;b=d>>(j-2)&1
        pre^=a^((1^s(j)^s(2))&(a^b))
    pre^=((d>>4)&1)^((1^((d>>4)&1))&(s(5)^s(2)^((d>>3)&1)))^((d>>5)&1)
    assert np.all((N&1)==pre)
    # HMR sign for the out-of-place decoded bit is 0 for m=0 and the above XOR for m=1.
    return len(z)*2
if __name__=='__main__':
    out={}
    for m in (4,5,6,7):
        for sh in (m-2,m-1,m):
            for kind in ('a','r'):
                k=f'm{m}sh{sh}'+kind;out[k]=factor(m,sh,kind)
                print(k,out[k]['products'])
    out['c7_assignments_outcomes']=test44()
    Path('r2_rps.json').write_text(json.dumps(out,indent=2)+'\n')