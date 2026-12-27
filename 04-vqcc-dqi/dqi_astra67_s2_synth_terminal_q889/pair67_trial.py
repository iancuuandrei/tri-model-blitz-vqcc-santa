# SPDX-License-Identifier: Apache-2.0
"""Paired Hermite slot, changed denominator coordinates and one-reciprocal recovery.
Run with standard Python from the workspace. All state is local to this test.
"""
import json,random
from pathlib import Path
from collections import Counter
W=Path(__file__).resolve().parent
MOD=0x1053
def pm(x,y):
    a=0
    while y:
        if y&1:a^=x
        y>>=1;x<<=1
        if x>=4096:x^=MOD
    return a
exp=[1]
for i in range(1,4095):exp.append(pm(exp[-1],2))
assert len(set(exp))==4095
log=[0]*4096
for j,x in enumerate(exp):log[x]=j
exp*=2
def f(x,y):
    return exp[log[x]+log[y]] if x and y else 0
def fi(x):
    return exp[4095-log[x]] if x else 0
def mul(x,y):
    a,b=x&4095,x>>12
    c,d=y&4095,y>>12
    bd=f(b,d)
    return (f(a,c)^f(2048,bd)) | ((f(a,d)^f(b,c)^bd)<<12)
def bar(x):return x^(x>>12)
def norm(x):return mul(x,bar(x))
def inv(x):return mul(bar(x),fi(norm(x)))
def evaluate(p,alpha):
    y=z=0
    for v in reversed(p):z,y=y^mul(z,alpha),v^mul(y,alpha)
    return y,z
def expand(p,a):return (p&4095)^f(p>>12,a),p>>12
def prefix(n,d,p,t,k):
    lo,hi=expand(p,t)
    w=[0]*(len(d)+1)
    for i,c in enumerate(n):
        w[i]^=f(k,c);w[i+1]^=c;w[i+2]^=c
    for i,c in enumerate(d):
        w[i]^=f(lo,c);w[i+1]^=f(hi,c)
    return w
def pair(a,y,ad,yd):
    # A=qN+P D, Y=qD+Q A. Here q'=1, A(alpha)=a, Y(alpha)=y.
    # B=N(a) D(alpha) is the new denominator, different from either old one.
    n=norm(a)
    g=mul(y,bar(a))
    B=mul(n,yd)^mul(g,ad)^mul(g>>12,a)
    h=norm(B)
    common=fi(f(n,h))
    return mul(mul(a,bar(B)),f(f(n,n),common)),mul(g,f(h,common)),B
def main():
    order=json.loads((W/'src/stack/placement.json').read_text())['order'][1:]
    rnd=random.Random(67012)
    totals=Counter()
    for trial in range(65536):
        j=trial%16
        t=2*order[j];alpha=t^4096
        k=f(t,t)^t^2048
        assert mul(alpha,alpha)^alpha==k
        r=32-2*j
        n=[rnd.randrange(4096) for _ in range(r)]
        d=[rnd.randrange(4096) for _ in range(r+1)]
        p=rnd.randrange(1,1<<24)
        q=rnd.randrange(1<<24)
        if trial<16:q=0
        if 16<=trial<32:p=1<<j
        if 32<=trial<48:d=[1]+[0]*r
        aa=prefix(n,d,p,t,k)
        yy=prefix(d,aa,q,t,k)
        dd,_=evaluate(d,alpha);a,ad=evaluate(aa,alpha);y,yd=evaluate(yy,alpha)
        assert a==mul(p,dd) and y==mul(q,a)
        assert dd==yd^mul(q,ad)^mul(q>>12,a)
        if not (a and dd):
            totals['singular']+=1
            continue
        p1,q1,B=pair(a,y,ad,yd)
        assert (p1,q1)==(p,q) and B==mul(norm(a),dd)
        assert mul(y,inv(a))==q and mul(a,inv(dd))==p
        totals['pairs']+=1
        totals['equal_divisors']+=int(a==dd)
        totals['equal_norms']+=int(norm(a)==norm(dd))
        # Nonlinear joint chart: B0=norm(D) and C=(D^bar)^(-1).
        # The first residue is changed to R=bar(D)*A. A scalar product
        # reconstructs both coefficients, including the second-slot derivative.
        t0=norm(dd); v=mul(bar(dd),a); c=inv(bar(dd))
        assert mul(c,t0)==dd and mul(v,fi(t0))==p
        totals['changed_D_roundtrips']+=1
    # In a base-field Moebius chart p -> (a*p+b)/(c*p+d), every c != 0
    # has a pole. Choose d=1 and a=0,b=1 for all 4095 distinct tests.
    for c in range(1,4096):
        p=fi(c)
        assert mul(c,p)==1
        totals['nonzero_poles']+=1
    # At p=0 the inverse chart collapses Y=qD if shared inversion is inv0.
    # Choose Q=0, P=0, D=1. The recoverable earlier denominator is nonzero.
    zero_limit=pair(0,0,1,1)
    # A=0 is not a unit. Independent examples with the same singular A but
    # different Q both yield Y(α)=0. No promise of recovery is made.
    formulas={'g':99,'n':42,'B':84+99+84,'h':42,'n_h':42,
              'reciprocal':57,'Qscale':42,'Q':84,'Pscale':42,'P_adjoint':99,'P':84}
    result=dict(counts=totals,seed=67012,slot_pairs=16,nodes=order,
                rank_cost=formulas,paired_value_only=sum(formulas.values()),
                native_closings=2*338,standalone_scratch_n_g_and_B=60,
                standalone_Q=865+60,zero_example=zero_limit,
                standalone_peak_scope='Simultaneous separate n,g,B registers beyond the 865 live entry. Before inverse work.',
                same_r_products=True)
    (W/'pair_trial.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':main()
