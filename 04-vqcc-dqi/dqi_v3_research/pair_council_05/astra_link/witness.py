# SPDX-License-Identifier: Apache-2.0
"""Witnesses over GF(4096) for the phase obstruction at the actual R4 cuts."""
import numpy as np
import hashlib
from bridge import mul, vm, INV


def rank(rows):
    a=np.stack(rows).astype(np.uint16)
    n,m=a.shape
    p=0
    piv=[]
    for j in range(m):
        k=np.flatnonzero(a[p:,j])
        if not len(k):
            continue
        i=p+int(k[0])
        a[[i,p]]=a[[p,i]]
        a[p]=vm(a[p],INV[a[p,j]])
        if p+1<n:
            a[p+1:] ^= vm(a[p+1:,j:j+1],a[p:p+1])
        piv.append(j)
        p+=1
    return p,piv


def homogeneous(fixed,count):
    # 1 / prod(1+xz) in ascending order, independent of the H candidate.
    h=[1]+[0]*count
    for x in fixed:
        for i in range(1,len(h)):
            h[i]^=mul(x,h[i-1])
    return np.array(h,np.uint16)


def extend(base, x):
    x=np.array(x,np.uint16)
    a=np.empty((len(x),len(base)),np.uint16)
    a[:,0]=1
    for i,b in enumerate(base[1:],1):
        a[:,i]=vm(a[:,i-1],x)^b
    return a


def moving(r,top):
    # The low moments e_(r-1) give h_1,...,h_top on the high side.
    # A two-bit or higher cube in x kills every affine function of live D or E,R.
    start=1 if r==35 else 4
    fixed=list(range(start,start+r-2))
    arr=[]
    for y in (90,91):
        v=extend(homogeneous(fixed+[y],top),np.arange(256,384,dtype=np.uint16))
        # Mobius transform inside the affine 7-cube.
        for bit in (1,2,4,8,16,32,64):
            for i in range(128):
                if i&bit:
                    v[i]^=v[i^bit]
        arr.extend(v[i,1:] for i in range(128) if i.bit_count()>1)
    assert rank(arr)==(top-2,list(range(2,top)))
    # E_(r-2) in the low moments gives h_(i+1) + d1 h_i.
    base=homogeneous(fixed,top+1)
    z=np.zeros(top,np.uint16)
    for dx,dy in ((1,1),(2,int(INV[2]))):
        for x in (1024,1024^dx):
            for y in (2048,2048^dy):
                assert min(x,y)>max(fixed) and x!=y
                h=extend(extend(base,[x])[0],[y])[0]
                z ^= h[2:] ^ vm(h[1:-1],h[1])
    assert z[0]==0 and z[1]==(2^int(INV[2]))
    arr.append(z)
    assert rank(arr)==(top-1,list(range(1,top)))
    return arr


def poly(xs):
    b=[1]
    for x in xs:
        b=[mul(u,x)^v for u,v in zip(b+[0],[0]+b)]
    return np.array(b,np.uint16)


def ev(P,z):
    a=0
    for b in reversed(P):
        a=mul(z,a)^int(b)
    return a


def divide(C,s,p):
    x=C.copy()
    for i in range(len(x)-1,1,-1):
        x[i-1]^=mul(int(x[i]),s)
        x[i-2]^=mul(int(x[i]),p)
    return x[:-1]  # R0,R1,E0,...,E30 (leading one omitted)


def last(post):
    # For q1=(X+1)(X+2), q2=(X+1)(X+3), use Lagrange to sum differences of
    # valid split C. Before contractions enforce Delta C=1, after enforce Delta C=q.
    fixed=list(range(100,133))
    out=np.zeros(37 if post else 35,np.uint16)
    ext=np.zeros(33,np.uint16)
    count=0
    for b in (2,3):
        q=[b,b^1,1]
        z=np.zeros(34,np.uint16)
        for t in fixed:
            other=[a for a in fixed if a!=t]
            basis=poly(other)
            diff=mul(ev(q,t) if post else 1,int(INV[ev(basis,t)]))
            a=next(j for j in range(256,4096) if (j^diff)>132)
            assert diff
            for u in (a,a^diff):
                c=np.array([0]+basis.tolist(),np.uint16)^np.append(vm(basis,np.uint16(u)),np.uint16(0))
                z ^= c
                ext ^= divide(c,b^1,b)
                count+=1
                # Slo=e_0: S_r through S_(r+top-1) are D_0 h_0,D_0 h_1,...
                d0=int(c[0]) if post else mul(int(c[0]),b)
                # The higher entries of the last row need not be recorded.
                out[0] ^= d0
        target=np.zeros(34,np.uint16)
        if post:
            target[:3]=q
        else:
            target[0]=1
        assert np.array_equal(z,target)
    assert out[0]==1 and not ext.any()
    # Projection onto the only column not spanned by the other rows.
    return out,count


def result():
    before=moving(35,35)
    post=moving(33,37)
    plain,piv=rank(before)
    assert plain==34
    x,c=last(False)
    y,d=last(True)
    pre=rank(before+[x])[0]
    end=rank(post+[y])[0]
    # At (N,D), N=X^34 makes S_j=h_j, including all 35 missing coordinates.
    high=moving(35,69)
    n=rank([a[34:] for a in high])[0]
    assert pre==35 and end==37 and n==35
    return dict(Slow_D_high_rank_bits=plain*12,Slow_q2_high_rank_bits=pre*12,
                post_contractions_S33_69_rank_bits=end*12,ND_high_rank_bits=n*12,
                degree_modulo=2,cubes=2,cube_size=128,extra_pairs_of_differences=2,
                support_evaluations_for_last=[c,d],first_sha256=hashlib.sha256(np.stack(before).tobytes()).hexdigest(),
                scope='Ranks on the promise via independent continuation in the amplitudes. No lower bound on interleaved nonlinear operations.')



def weighted_certificate():
    # Coefficients in F[Y]/(Y^117+1), Y=X^35. The public weights have no zero on F*.
    from bridge import power
    def recip(c):
        d=1^power(c,117)
        assert d
        h=np.zeros(4095,np.uint16)
        h[::35]=[mul(power(c,116-j),int(INV[d])) for j in range(117)]
        return h
    A,B=recip(2),recip(4)
    AB=vm(A^B,INV[6])
    one=np.zeros(4095,np.uint16)
    one[0]=1
    assert np.array_equal(vm(A,np.uint16(2))^np.roll(A,35),one)
    assert np.array_equal(vm(B,np.uint16(4))^np.roll(B,35),one)
    assert np.array_equal(vm(AB,np.uint16(8))^vm(np.roll(AB,35),np.uint16(6))^np.roll(AB,70),one)
    out={}
    for k,h in [('A',A),('B',B),('AB',AB)]:
        m=np.stack([np.roll(h,i)[2065:2135] for i in range(70)],axis=1)
        p,_=rank(m)
        assert p==(70 if k=='AB' else 35)
        out[k]=dict(field_rank=p,bit_rank=12*p,minor_sha256=hashlib.sha256(m.tobytes()).hexdigest())
    # Degrees for any surviving unweighted coordinate with highest index j.
    spectrum={str(d):12*max(0,70-((1<<d)-1)) for d in range(1,8)}
    assert spectrum=={'1':828,'2':804,'3':756,'4':660,'5':468,'6':84,'7':0}
    out['one_rank_above_degree']=spectrum
    out['row_interval_inclusive']=[2065,2134]
    return out

