# SPDX-License-Identifier: Apache-2.0
"""E4, value-level algebraic reference. No reversible ledger is implied."""
from itertools import permutations
import numpy as np
from pathlib import Path
import math,json,hashlib,time,psutil
from three import AS,root3,omega,mul,inv,div,sq,power,vmul,weighted,root
def moments(X,G):
    z=G.copy()
    cols=[]
    for _ in range(8):
        cols.append(np.bitwise_xor.reduce(z,axis=1))
        z=vmul(z,X)
    return np.column_stack(cols)
def determinant(cols):
    # The signs of permutations disappear in characteristic two.
    k=len(cols)
    result=np.zeros_like(cols[0][0])
    for perm in permutations(range(k)):
        result^=mul(*[cols[j][perm[j]] for j in range(k)])
    return result
def cramer(M,k):
    V=M.T
    cols=[list(V[i:i+k]) for i in range(k)]
    D=determinant(cols)
    rhs=list(V[k:2*k])
    co=[]
    for i in range(k):
        n=determinant(cols[:i]+[rhs]+cols[i+1:])
        assert np.all(n[D==0]==0)
        co.append(div(n,D))
    return co,D
def quad(s,p):
    # Root of X^2+sX+p. The repeated-root branch is unique when s=0.
    z=div(p,sq(s))
    y=AS[z]
    assert np.array_equal(sq(y)^y,z)
    a=mul(s,y)^mul(1^mul(s,inv(s)),power(p,2048))
    assert np.array_equal(mul(a,a^s),p)
    return a
def forward(M):
    (h,f,e,d),delta=cramer(M,4)
    # A pairing gives two monic quadratics with nonzero sums u and w.
    # B = u*w solves B^3 + (e^2+d*f) B + d*f*e+f^2+d^2*h = 0.
    df=mul(d,f)
    p=sq(e)^df
    q=mul(df,e)^sq(f)^mul(sq(d),h)
    assert np.array_equal(q==0,delta==0)
    zeta=div(power(p,3),sq(q))
    rho=AS[zeta]^1
    assert np.array_equal(sq(rho)^rho,zeta) and np.all(rho!=0)
    t=root3(mul(q,rho))
    B=t^div(p,t)
    assert np.array_equal(power(B,3)^mul(p,B),q)
    z=e^B
    u=quad(d,B);w=d^u
    # If d != 0 the linear relation uniquely assigns the two constant terms.
    # If d = 0 the two sums coincide. The quadratic already has the desired pairing.
    # Avoid solving a quadratic off its image by feeding the same z,h on both branches.
    same=1^mul(d,inv(d))
    v=div(f^mul(u,z),d)^mul(same,quad(z,h))
    v2=z^v
    assert np.array_equal(mul(v,v2),h)
    assert np.array_equal(mul(u,v2)^mul(w,v),f)
    x1=quad(u,v);x2=x1^u
    x3=quad(w,v2);x4=x3^w
    roots=np.sort(np.column_stack((x1,x2,x3,x4)),axis=1)
    x=roots[:,0]
    A=x^d;C=mul(A,x)^e;J=mul(C,x)^f
    denominator=mul(d,sq(x))^f
    assert np.array_equal(denominator==0,delta==0)
    g=div(M[:,3]^mul(A,M[:,2])^mul(C,M[:,1])^mul(J,M[:,0]),denominator)
    stats=dict(pads=int((delta==0).sum()),full_rank_sum_zero=int(((d==0)&(delta!=0)).sum()),
               full_rank_p_zero=int(((p==0)&(delta!=0)).sum()),
               full_rank_first_moment_zero=int(((M[:,0]==0)&(delta!=0)).sum()),
               full_rank_first_three_moments_zero=int(((np.count_nonzero(M[:,:3],axis=1)==0)&(delta!=0)).sum()))
    return np.column_stack((M[:,:6],x,g)),roots,stats
def reverse(M):
    x=M[:,6];g=M[:,7]
    v=[g]
    for _ in range(7):v.append(mul(v[-1],x))
    prefix=M[:,:6]^np.column_stack(v[:6])
    # If rank < 3, only the top k-by-k principal block at the true rank k
    # is guaranteed invertible. Use that largest rank, even with holes below.
    sel=np.zeros(len(M),dtype=np.uint16)
    a=np.zeros_like(sel);b=np.zeros_like(sel)
    for k in (3,2,1):
        cs,D=cramer(prefix,k) if k==3 else cramer_small(prefix,k)
        ok=mul(1^sel,mul(D,inv(D)))
        r=[prefix[:,i] for i in range(6)]
        for j in (6,7):
            y=np.zeros_like(sel)
            for i,c in enumerate(cs):y^=mul(c,r[j-k+i])
            r.append(y)
        a^=mul(ok,r[6]);b^=mul(ok,r[7]);sel^=ok
    return np.column_stack((M[:,:6],a^v[6],b^v[7]))
def cramer_small(M,k):
    # When testing an order below the true rank, det=0 need not imply
    # all Cramer numerators vanish. Totalized field operations are intentional.
    if k==1:return [div(M[:,1],M[:,0])],M[:,0]
    A,B,C,D=M.T[:4]
    delta=mul(A,C)^sq(B)
    return [div(mul(B,D)^sq(C),delta),div(mul(A,D)^mul(B,C),delta)],delta
def run():
    start=time.monotonic()
    data=weighted(full=True)
    prior=json.loads((root/'receipts'/'chain.json').read_text(encoding="utf-8"))["VERIFIED"]
    assert hashlib.sha256(data.tobytes()).hexdigest()==prior["pair_sha256"]
    X=data[:,31:35].copy();G=data[:,66:].copy()
    # Full rank, all 1023 parallel 2-flats away from zero, and every nonzero
    # scaling of {1,2,3,4} with the first three moments forced to vanish.
    flats=np.arange(4,4096,dtype=np.uint16).reshape((-1,4))
    z=np.arange(1,4096,dtype=np.uint16)
    special=np.sort(np.column_stack([mul(z,np.uint16(i)) for i in (1,2,3,4)]),axis=1)
    def lagrange(x):
        return np.column_stack([inv(mul(*[x[:,i]^x[:,j] for j in range(4) if j!=i])) for i in range(4)])
    X=np.vstack((X,flats,special))
    G=np.vstack((G,lagrange(flats),lagrange(special)))
    M=moments(X,G)
    selected,roots,stats=forward(M)
    expected=np.column_stack((M[:,:6],X[:,0],G[:,0]))
    assert np.array_equal(selected,expected)
    complete=X[:,0]!=0
    assert np.array_equal(roots[complete],X[complete]) and not np.any(roots[~complete])
    assert np.array_equal(reverse(expected),M)
    assert stats['full_rank_sum_zero']>=1023 and stats['full_rank_first_three_moments_zero']>=5118
    out={"VERIFIED":{"scope":"E4 direct field identities only. Dense Cramer evaluation is a test reference.",
        "cases":len(M),"weighted_n":102400,"shared_directed":40,"extra_directed":5118,"forward_errors":0,
        "reverse_errors":0,"root_set_errors":0,"unexpected_singularities":0,**stats,"peak_RSS_bytes":psutil.Process().memory_info().peak_wset,
        "seconds":round(time.monotonic()-start,3)},
        "PROJECTED":{"reversible_schedule":False,"HMR":"unchecked","Q":None,"T":None,"eligible":False}}
    print(json.dumps(out,indent=2))
    (root/'receipts'/'e4_algebra.json').write_text(json.dumps(out,indent=2)+'\n',encoding="utf-8")
if __name__=="__main__":run()
