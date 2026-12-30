# SPDX-License-Identifier: Apache-2.0
"""Data-multiplication-counted versions. Constants from the evaluation
and interpolation matrices are viewed as bit-linear. No gate claims."""
from local4 import *
from chart import vdm,powrow
class Ledger:
    def __init__(self):self.fees=collections.Counter();self.inv=collections.Counter()
    def times(self,k,x,y):
        self.fees[k]+=1
        return mul(x,y)
    def reciprocal(self,k,x):
        self.inv[k]+=1;assert x.all()
        return I[x]
    def counts(self):
        return dict(products=sum(self.fees.values()),inverses=sum(self.inv.values()),
                    parts=dict(self.fees),reciprocals=dict(self.inv))
def linear(x,c):
    return np.bitwise_xor.reduce(mul(x,np.asarray(c,np.int32)[:,None]),axis=0)
def dotpair(c,tag,x,y):
    # [z^(r-1),z^r] of x*y. x may have r or r+1 terms.
    r=len(y);assert r<=len(x)<=r+1
    x=cut(x,r+1)
    out=blank(2,x.shape[1])
    for pt,row in enumerate(vdm(r+1)):
        z=c.times(tag,linear(x,row),linear(y,powrow(pt,r)[::-1]))
        out[0]^=z;out[1]^=mul(pt,z)
    return out
def mul2(c,tag,x,y):
    p=c.times(tag,x[0],y[0]);q=c.times(tag,x[1],y[1])
    v=c.times(tag,x[0]^x[1],y[0]^y[1])
    return np.stack((p,p^q^v,q))
def peel(c,tag,a,b,n,known=False):
    # a=f b+z² d. Contract n output coordinates with n+1 controls.
    M=lambda x,y:c.times(tag,x,y)
    inv=c.reciprocal(tag,b[0])
    l=M(a[0],inv);h=M(l,b[1]);s=M(a[1]^h,inv)
    if known:
        assert n==2
        d=np.stack((np.ones_like(h),a[3]^M(l,b[3])^M(s,b[2])))
    else:
        d=a[2:n+2].copy()
        for u,row in enumerate(vdm(n+1)):
            v=M(s^mul(u,l),linear(b[1:n+2],row))
            d^=mul(np.asarray(powrow(u,n),np.int32)[:,None],v)
    return np.stack((l,s)),d
def header(c,a,b,initial):
    f3,z=peel(c,'peel3',a,b,4)
    f2,d=peel(c,'peel2',b,z,2,initial)
    u=mul2(c,'numerator',f3,f2)
    u[2]^=1
    return u,d
def inverse_high(c,a):
    # r=a*r² gives five products for r1..3 instead of six.
    M=lambda x,y:c.times('low_r',x,y)
    r0=c.reciprocal('a',a[0]);r1=M(a[1],sq(r0))
    r2=M(a[2],sq(r0))^M(a[0],sq(r1))
    r3=M(a[3],sq(r0))^M(a[1],sq(r1))
    h=sq(np.stack((r0,r1,r2,r3)));v=blank(4,a.shape[1])
    for k in (0,1):v[k::2]=dotpair(c,'high_r',sh(a[k:8:2],1),h)
    return v
def run(c,v,initial):
    a,b,T=v['a'],v['b'],v['T']
    u,d=header(c,a,b,initial)
    r=inverse_high(c,a)
    eta=dotpair(c,'projection',r,u)
    z=mul2(c,'output',a[:2],T^eta)
    q=c.reciprocal('d',d[0]) if not initial else None
    y0=z[0] if initial else c.times('div',z[0],q)
    y1=z[1]^c.times('div',y0,d[1])
    if not initial:y1=c.times('div',y1,q)
    return np.stack((y0,y1)),u,d,eta
def test(algorithm):
    table={}
    for m in (18,28):
        record=None;rows={}
        for cohort in ('directed','historical','weighted'):
            n=0;h=hashlib.sha256();dhash=hashlib.sha256()
            for pos,full in batches4(m,cohort):
                live=full['active'];out=full['T'].copy()
                if live.any():
                    v={k:x[:,live] for k,x in full.items() if k!='active'}
                    c=Ledger();Y,u,d,eta=algorithm(c,v,m==18);out[:,live]=Y
                    eq(d,v['d0']);eq(u,v['u']);eq(transition(Y,v['a'],d,eta,True),v['T'])
                    if record is None:record=c.counts()
                    else:assert record==c.counts()
                    n+=len(Y[0]);dhash.update(canonical_bytes(np.vstack((Y,eta,d))))
                eq(out,full['Y']);h.update(canonical_bytes(out))
            rows[cohort]=dict(active=n,output_sha=h.hexdigest(),auxiliary_sha=dhash.hexdigest())
        table[str(m)]=dict(cost=record,cohorts=rows,errors=0)
    return table
def main():
    from pricing import price
    tab=test(run);n=sum(v['cost']['products'] for v in tab.values())
    print('VERIFIED',[(k,v['cost']) for k,v in tab.items()])
    done4('middle4',dict(sites=tab,scope='Word-only forward composition, inverse checked with the independent reciprocal transition. Off branch exempt and preserved.'),
         dict(M=n,I=7,free=price(n,7),tariff=price(n,7,66),full_T=None,complete_Q=None,build=False,net_saving=None))
if __name__=='__main__':main()
