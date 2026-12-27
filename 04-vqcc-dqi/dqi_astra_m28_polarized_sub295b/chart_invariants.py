# SPDX-License-Identifier: Apache-2.0
"""Check the two distinguished projective directions of each emitted aligned half-step.
Uses only the compiler's placement record and the fixed field modulus.
"""
from pathlib import Path
import sys,json,collections
P=Path(__file__).resolve().parent
D=2048
def mul(x,y):
    z=0
    while y:
        if y&1:z^=x
        x<<=1
        if x&4096:x^=0x1053
        y>>=1
    return z
def power(x,n):
    r=1
    while n:
        if n&1:r=mul(r,x)
        x=mul(x,x);n>>=1
    return r
def inv(x):
    assert x
    return power(x,4094)
def trace(x):
    a=0
    for _ in range(12):
        a^=x;x=mul(x,x)
    assert a in (0,1)
    return a
def add(x,y):return x[0]^y[0],x[1]^y[1]
def conj(z):return z[0]^z[1],z[1]
def kmul(z,w):
    a,b=z;c,d=w
    t=mul(b,d)
    return mul(a,c)^mul(D,t),mul(a,d)^mul(b,c)^t
def norm(z):
    x,y=kmul(z,conj(z))
    assert y==0
    return x
def kinv(z):return kmul(conj(z),(inv(norm(z)),0))
def kappa(n):
    v=n<<1
    return D^mul(v,v)^v
def roots(t):
    # N(t z + conjugate z) + N(z) is a homogeneous quadratic in z0,z1.
    def p(z):return norm(add(kmul(t,z),conj(z)))^norm(z)
    a=p((1,0));c=p((0,1));b=p((1,1))^a^c
    assert b==norm(t) and b!=0
    if not a:
        z,w=(1,0),(mul(c,inv(b)),1)
    else:
        # Solve the linear binary equation a*x^2 + b*x = c.
        basis={}
        for i in range(12):
            x=1<<i
            val=mul(a,mul(x,x))^mul(b,x)
            while val:
                h=val.bit_length()
                if h not in basis:
                    basis[h]=(val,x)
                    break
                m,v=basis[h];val^=m;x^=v
        assert len(basis)==11
        x=0
        while c:
            m,v=basis[c.bit_length()];c^=m;x^=v
        z,w=(x,1),(x^mul(b,inv(a)),1)
    assert not p(z) and not p(w) and z!=w
    return z,w
def check(t):
    z,w=roots(t)
    h=kmul(w,kinv(z));s=kmul(h,h)
    m=norm(s);tr=s[1]
    assert tr and m
    den=1^tr^m
    alpha=mul(m,inv(den));beta=inv(den)
    assert add((alpha,0),kmul((beta,0),s))==kmul(s,kinv(add((1,0),s)))
    delta=mul(m,inv(mul(tr,tr)))
    assert delta==mul(mul(alpha,beta),inv(power(1^alpha^beta,2)))==inv(power(norm(t),2))
    assert trace(delta)==1
    degree=next(i for i in (1,2,3,4,6,12) if power(delta,1<<i)==delta)
    return dict(delta=delta,degree=degree,alpha=alpha,beta=beta,root0=z,root1=w)
def main():
    source=json.loads((P/'focus/stack/placement.json').read_text())
    assert source==json.loads((P/'standalone/stack/placement.json').read_text())
    order=source['order']
    rows=[]
    for a in source['aligned']:
        u,w=source['charts'][str(a)]['t']
        for j in range(2,a):
            diff=kappa(order[a])^kappa(order[j])
            for kind,beta in [('A',0),('B',inv(power(diff,2048)))]:
                t=(u^beta,w)
                rows.append(dict(a=a,j=j,kind=kind,t=t,**check(t)))
    assert len(rows)==190
    out=dict(steps_per_direction=len(rows),distinct_parameters=len(set(tuple(x['t']) for x in rows)),
             absolute_degree=dict(collections.Counter(x['degree'] for x in rows)),
             fits_GF4=sum(2%x['degree']==0 for x in rows),fits_GF8=sum(3%x['degree']==0 for x in rows),
             fits_GF16=sum(4%x['degree']==0 for x in rows),entries=rows)
    print({k:v for k,v in out.items() if k!='entries'})
    print('GF16 candidates',[(r['a'],r['j'],r['kind']) for r in rows if 4%r['degree']==0])
    dest=P/'receipts/chart-invariants.json'
    if '--check' in sys.argv:
        assert json.loads(dest.read_text())==json.loads(json.dumps(out))
    else:
        with dest.open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
