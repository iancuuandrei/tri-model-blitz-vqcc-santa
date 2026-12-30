# SPDX-License-Identifier: Apache-2.0
"""E3 value map only, with no free coherent use of the classical oracle.
GF(4096) vector ops follow polynomial basis 0x1053. All inverses are totalized at zero.
"""
import json, hashlib, time, sys
from pathlib import Path
import numpy as np
import psutil
from boolean import artin,trace
from check import exp, vmul, weighted, root, pack, terms
L=np.zeros(4096,dtype=np.int32)
L[exp[1:]]=np.arange(4095)
def power(x,n):
    V=exp[1+((L[x]*n)%4095)]
    return np.where(x==0,0,V).astype(np.uint16)
def inv(x):return power(x,-1)
def sq(x):return power(x,2)
def mul(*a):
    y=a[0]
    for v in a[1:]:y=np.where((y==0)|(v==0),0,exp[1+(L[y]+L[v])%4095]).astype(np.uint16)
    return y
def div(x,y):return mul(x,inv(y))
def cw(n):return np.uint16(exp[1+n%4095])
AS=np.empty(4096,dtype=np.uint16)
for j in range(4096):AS[artin(j)]=j
eta=cw(455);omega=cw(1365)
# Affine interpolation on the three vertices 1,omega,omega^2 of GF(4)*.
# The extension's fourth value is forced by the affine identity.
c0=np.uint16(1)^cw(-455)^cw(-910)
def root3(z):
    v=power(z,455)
    alpha=(v&1) # solve in the fixed basis (1,omega) with a nontrivial high bit
    b=(v>>int(omega).bit_length()-1)&1
    a=alpha^(b&(omega&1))
    c=c0^(a*(c0^np.uint16(1)))^(b*(c0^cw(-455)))
    assert np.all((v==0)|(v==1)|(v==omega)|(v==(omega^1)))
    t=mul(power(z,152),c)
    assert np.array_equal(power(t,3),z)
    return t
def forward(M):
    A,B,C,D,E,F=M.T
    i00=mul(C,E)^sq(D)
    i01=mul(B,E)^mul(C,D)
    i02=mul(B,D)^sq(C)
    i11=mul(A,E)^sq(C)
    i12=mul(A,D)^mul(B,C)
    i22=mul(A,C)^sq(B)
    det=mul(A,i00)^mul(B,i01)^mul(C,i02)
    # H diag-offset columns for recurrence X^3 + d X^2 + e X + f.
    cinv=inv(det)
    f=mul(cinv,mul(i00,D)^mul(i01,E)^mul(i02,F))
    e=mul(cinv,mul(i01,D)^mul(i11,E)^mul(i12,F))
    d=mul(cinv,mul(i02,D)^mul(i12,E)^mul(i22,F))
    p=e^sq(d);q=f^mul(d,e)
    assert np.array_equal(det==0,q==0)
    zeta=div(power(p,3),sq(q))
    rho=AS[zeta]^1
    assert np.all(rho!=0) and np.array_equal(sq(rho)^rho,zeta)
    Z=mul(q,rho)
    t=root3(Z)
    u=div(p,t)
    r0=d^t^u
    r1=d^mul(omega,t)^mul(omega^1,u)
    r2=d^mul(omega^1,t)^mul(omega,u)
    x=np.minimum(np.minimum(r0,r1),r2)
    assert np.array_equal(x==0,det==0)
    h=x^d
    denom=sq(x)^e
    assert np.array_equal(denom==0,det==0)
    g=div(C^mul(h,B)^mul(e^mul(x,h),A),denom)
    stats=dict(padded=int(np.sum(det==0)),three_p_zero=int(np.sum((p==0)&(det!=0))),
               three_leading_minor_zero=int(np.sum((i22==0)&(det!=0))),
               three_first_moment_zero=int(np.sum((A==0)&(det!=0))),
               root_branch_counts=[int(np.sum((x==r)&(det!=0))) for r in (r0,r1,r2)])
    return np.column_stack((M[:,:4],x,g)),stats
def reverse(M):
    x,g=M[:,4],M[:,5]
    # Remove the known term from the prefix. The remaining support has at most two nodes.
    A=M[:,0]^g;B=M[:,1]^mul(x,g)
    C=M[:,2]^mul(sq(x),g);D=M[:,3]^mul(power(x,3),g)
    delta=mul(A,C)^sq(B);di=inv(delta)
    b=mul(mul(A,D)^mul(B,C),di)^mul(1^mul(delta,di),div(B,A))
    c=mul(mul(B,D)^sq(C),di)
    E=mul(b,D)^mul(c,C)
    F=mul(b,E)^mul(c,D)
    return np.column_stack((M[:,:4],E^mul(g,power(x,4)),F^mul(g,power(x,5))))
def synd(X,G):
    z=G.copy()
    cols=[]
    for _ in range(6):
        cols.append(np.bitwise_xor.reduce(z,axis=1))
        z=vmul(z,X)
    return np.column_stack(cols)
def run():
    t0=time.monotonic()
    fast="--quick" in sys.argv
    data=weighted(small=fast,full=True)
    ref=json.loads((root/'receipts'/'linked.json').read_text(encoding="utf-8"))["VERIFIED"]
    assert fast or hashlib.sha256(data.tobytes()).hexdigest()==ref['pair_sha256']
    X=data[:,32:35].copy();G=data[:,67:].copy()
    # Directed supports giving p=0 (cube-root orbits), small Hankel rank and deficient prefixes.
    j=np.arange(1,4096,dtype=np.uint16)
    orbit=np.sort(np.column_stack((j,mul(j,omega),mul(j,omega^1))),axis=1)
    weights=np.column_stack((j,cw(3)^j,j)).astype(np.uint16)
    weights[weights==0]=1
    def lagrange(x):
        return np.column_stack([inv(mul(x[:,i]^x[:,(i+1)%3],x[:,i]^x[:,(i+2)%3])) for i in range(3)])
    special=np.empty((4093,3),dtype=np.uint16)
    # Use values 1,2,j with unshifted first two entries to get non-equivalent supports.
    special[:,0]=1;special[:,1]=2;special[:,2]=j[2:]
    X=np.vstack((X,orbit,special))
    G=np.vstack((G,weights,lagrange(special)))
    assert (np.diff(X.astype(np.int32),axis=1)>=0).all()
    all_values=np.arange(4096,dtype=np.uint16)
    cubes=np.unique(power(all_values,3))
    assert len(cubes)==1366
    root3(cubes)
    M=synd(X,G)
    selected,stats=forward(M)
    expected=np.column_stack((M[:,:4],X[:,0],G[:,0]))
    assert np.array_equal(selected,expected)
    assert np.array_equal(M,reverse(expected))
    assert stats['three_p_zero']>=4095 and stats['three_leading_minor_zero']>=4093
    assert sum(stats["root_branch_counts"])+stats['padded']==len(M)
    if "--circuit" in sys.argv:
        from cubic import E3,verify
        group16="--group16" in sys.argv
        if group16:
            from narrow_cubic import SmallE3 as E3
        verify()
        if fast:
            M=np.vstack((M[:20],M[-4:],np.zeros((1,6),dtype=np.uint16)))
            expected=np.vstack((expected[:20],expected[-4:],np.zeros((1,6),dtype=np.uint16)))
        print("Checking E3 on",len(M),"inputs",flush=True)
        words=pack(M)
        truth=pack(expected)
        out,fw=E3(words,len(M),terms).solve()
        assert out==truth
        print("E3 forward",fw,flush=True)
        restored,bw=E3(out,len(M),terms).solve(True)
        assert restored==words
        print("E3 inverse",bw,flush=True)
        if fast:return
        receipt={"VERIFIED":{"scope":"E3 isolated, previous 32 pairs packed, remaining 6 active words. No price assigned to E4..E35.",
            "forward":fw,"inverse":bw,"weighted_n":102400,"shared_directed":40,"additional_directed":8188,
            "cases":len(M),"input_sha256":hashlib.sha256(M.tobytes()).hexdigest(),"output_sha256":hashlib.sha256(expected.tobytes()).hexdigest(),
            "HMR_weighted_coefficients":(fw["ops"]["HMR"]+bw["ops"]["HMR"])*102400,"value_errors":0,"restoration_errors":0,
            "unpaid_HMR":0,"unexpected_singularities":0,"case_counts":stats,
            "peak_RSS_bytes":psutil.Process().memory_info().peak_wset,"seconds":round(time.monotonic()-t0,3)},
            "PROJECTED":{"full_Q":None,"total_score":None,"eligible":False}}
        if group16:
            receipt['VERIFIED']['scope']='16-bucket E3. 759 live wires on entry, 32 previous pairs compressed. E4..E35 missing.'
        (root/'receipts'/('e3_group16.json' if group16 else 'e3.json')).write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    if fast or "--group16" in sys.argv:return
    result={"VERIFIED":{"scope":"algebraic E3 and inverse, using real 3-node residuals from the shared cohort. Does not give a quantum circuit.",
            "cases":len(M),"weighted_n":102400,"original_directed":40,"extra_directed":len(M)-102440,
            "distinct_cubes_checked_including_zero":len(cubes),"omega":int(omega),"eta":int(eta),
            "forward_value_errors":0,"inverse_value_errors":0,"unexpected_singularities":0,**stats,
            "seconds":round(time.monotonic()-t0,3),"peak_RSS_bytes":psutil.Process().memory_info().peak_wset},
            "PROJECTED":{"Q":None,"T":None,"HMR":"unverified, no E3 gate schedule","build":False}}
    (root/'receipts'/'e3_algebra.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':run()
