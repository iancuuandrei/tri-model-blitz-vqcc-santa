# SPDX-License-Identifier: Apache-2.0
"""Two direct polynomial returns using exactly the quadratic descent of this build.
No circuit or verifier inputs. Compare in the physical scan chart, including P^2.
The unscaled version follows the one-cofactor identity suggested by Neon #5.
"""
from pathlib import Path
import random,json,sys
from collections import Counter
sys.path.insert(0,str(next((Path('stack/fixed_input/runs')).glob('*block-source'))))
from compact_finish import M,mul,add,scale,packed,pad,project,rem,square,factors,places,divexact
def mod(a,b):return M.trim(M.pmod(a,b))if a else []
def pack(a,b):
    return add(square(a),[0]+square(b))
def contract(Q,R,H,t):
    even=add(add(Q[0],scale(R[0],t)),add([0]+R[1],H))
    odd=add(add(Q[1],scale(R[1],t)),R[0])
    return pack(even,odd)
def lift(frames,leaf,h,t,scaled=False):
    Q=[[],[]]
    R=[[x]for x in leaf]
    P=[1]
    for j,(A,B,r,q,C,E,m,Y) in enumerate(reversed(frames)):
        for k in range(2):
            s,v=Q[k],R[k]
            if scaled:
                u=add(mul(m.poly,s),add(mul(q,v),mul(P,Y[k])))
                z=add(mul(m.poly,v),mul(r,u))
            else:
                # The child has C*s + E*v = (N+C*Y)/m.
                # p is the unique degree < 2 lift that makes q*v+Y+p*B divisible by m.
                a=add(mul(q,v),Y[k])
                p=m.quotient(m.reduce(a),m.reduce(B))
                u=add(s,divexact(add(a,mul(p,B)),m.poly))
                z=add(v,add(mul(p,C),mul(r,u)))
            assert len(u)<=2*j+2 and len(z)<=2*j+3,(case,j,scaled,len(A),len(B),len(C),len(E),len(u),len(z))
            lhs=add(mul(A,u),mul(B,z))
            rhs=add(mul(m.poly,add(mul(C,s),mul(E,v))),mul(C,mul(P,Y[k])))
            if scaled:rhs=mul(m.poly,rhs)
            assert lhs==rhs
            Q[k]=u;R[k]=z
        if scaled:P=mul(P,m.poly)
    return contract(Q,R,scale(P,h),t)
def rank(n,rows):
    piv={}
    for x in rows:
        while x:
            k=x.bit_length()-1
            if k not in piv:
                piv[k]=x;break
            x^=piv[k]
    return len(piv)
def rank_kernel():
    # Dimension of the residual determinant constraints in a pair of rows.
    # Any linear compressor for fixed child sources is allowed to be public.
    # Global linear span can only be smaller if there is a source-independent relation.
    out={}
    for n in range(3,18,2):
        # Generate the rank of [all Q coefficients, all R coefficients] in the scaled walk.
        # Record the observed span on generic sources. Each row has n independent inputs.
        d=(2*n-1)*12
        vals=[]
        for _ in range(2*d):
            S=[];T=[rng.randrange(4096)];P=[1]
            for j in range((n-1)//2):
                r,q,h=[[rng.randrange(4096)for k in range(2)]for a in range(3)]
                m=places[7-j]
                S=add(mul(m.poly,S),add(mul(q,T),mul(P,h)))
                T=add(mul(m.poly,T),mul(r,S))
                P=mul(P,m.poly)
            vals.append(sum(z<<(i*12)for i,z in enumerate(pad(S,n-1)+pad(T,n))))
        out[n]=dict(binary_span=rank(d,vals),coordinates=d,payload=n*12)
    return out
rng=random.Random(652139907)
cnt=Counter()
for case in range(1024):
    a=[rng.randrange(4096) for _ in range(17)]+[rng.randrange(1,4096)]
    b=[rng.randrange(4096) for _ in range(17)]
    y=[[rng.randrange(4096)for _ in range(17)]for i in range(2)]
    t,h=rng.randrange(4096),rng.randrange(4096)
    d=pack(add(b,scale(a,t)),a)
    N=pack(add(y[0],scale(a,h)),y[1])
    try:f,l=project(a,b,y)
    except ZeroDivisionError as e:
        cnt[str(e)]+=1;continue
    k=lift(f,l,h,t)
    kp=lift(f,l,h,t,True)
    p=square(factors(0,8))
    assert len(k)<=35 and len(kp)<=35
    assert mod(add(mul(square(a),k),N),d)==[]
    assert mod(mul(k,p),d)==kp==packed(f,l,h,t)
    cnt['matched']+=1
    cnt['would_be_wrong_without_scale']+=int(k!=kp)
# At the final level, Q0 and Q1 have 16 words each, R0 and R1 have 17 each.
# The separate arrays take 66 words rather than 34. With 865 live only 24 spare qubits remain.
print(json.dumps(dict(seed=652139907,trials=1024,counts=cnt,extra_if_both_pairs_live=32*12,
    spare=889-865,scaled_row_spans=rank_kernel()),indent=2))
