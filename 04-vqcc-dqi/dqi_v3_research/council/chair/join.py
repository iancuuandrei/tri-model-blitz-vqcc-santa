# SPDX-License-Identifier: Apache-2.0
"""Symbolic S3 join and inverse on a 28+7-word algebraic interface.
Use #76 pure word routines, never the build system. This is not a gate schedule.
"""
from pathlib import Path
import sys, random, json, os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'council/astra'))
from cut import M, ms, flat, mul, add, scale, pad, factors, project, packed, square, rank
from compact_finish import interp

m=flat(ms[0].poly)
R=flat(factors(1,8))
P=mul(m,R)
def mod(a,b):return M.trim(M.pmod(a,b))
def split(a,b):
    x,y=M.pdivmod(a,b)
    return M.trim(x),M.trim(y)
def inv(a,b):
    # Extended Euclid in the purely classical oracle, not costed as a circuit.
    x,y=[1],[]
    while b:
        h,r=split(a,b)
        a,b=b,r
        x,y=y,add(x,mul(h,y))
    assert len(a)==1 and a[0],a
    return scale(x,M.inv(a[0]))
def matrices(frames,gamma):
    a0,b0,r,q,c,e,_,_ = frames[0]
    b=[gamma,1]; r,q,c,e=map(flat,(r,q,c,e))
    g=add([1],mul(b,r)); k=add(mul(m,b),mul(q,g))
    L=add(flat(b0),mul(b,flat(a0)))
    assert L==add(mul(mul(m,g),e),mul(k,c))
    assert mod(mul(g,inv(g,m)),m)==[1]
    assert mod(mul(L,inv(L,R)),R)==[1]
    return b,q,c,e,g,k,L
def shear(eta,c,e,g,k):
    loS=mod(mul(e,eta),R)
    loT=mod(mul(c,eta),R)
    mix=add(mul(mul(m,g),loS),mul(k,loT))
    return split(mix,R)
def join(eta,h,H,tau,mat,omit=False):
    b,q,c,e,g,k,L=mat
    v=add(h,mul(q,tau))
    w=add([H],mul(b,tau))
    high=add(mul(g,v),mul(m,w))
    j,lo=shear(eta,c,e,g,k)
    assert len(j)<=7 and len(high)<=7
    assert lo==mod(mul(L,eta),R)
    if not omit:high=add(high,j)
    return add(lo,mul(R,high))
def undo(z,mat):
    b,q,c,e,g,k,L=mat
    hi,lo=split(z,R)
    eta=mod(mul(inv(L,R),lo),R)
    j,_=shear(eta,c,e,g,k)
    raw=add(hi,j)
    v=mod(mul(inv(g,m),raw),m)
    w,rem=split(add(raw,mul(g,v)),m)
    assert not rem and len(w)<=3
    w0,w1,w2=pad(w,3)
    tau=M.trim([w1^M.mul(b[0],w2),w2])
    H=w0^M.mul(b[0],tau[0] if tau else 0)
    return eta,add(v,mul(q,tau)),H,tau
def child(frames,leaf):
    s,t=[],M.trim(leaf)
    for i in reversed(range(1,8)):
        _,_,r,q,_,_,f,hh=frames[i];u=flat(f.poly)
        s=add(add(mul(u,s),mul(flat(q),t)),mul(flat(factors(i+1,8)),flat(*hh)))
        t=add(mul(u,t),mul(flat(r),s))
    tau,t0=split(t,R)
    # No assumption that E is a unit mod R: C and E may each vanish at some places.
    parts=[[],[]]
    for j in range(1,8):
        f=ms[j]
        for k in range(2):
            c=f.reduce(frames[0][4]);e=f.reduce(frames[0][5])
            p=f.reduce(t0[k::2]) if any(c) else f.reduce(s[k::2])
            parts[k].append(f.quotient(p,c if any(c) else e))
    eta=flat(*(interp(1,8,row) for row in parts))
    assert s==mod(mul(flat(frames[0][5]),eta),R)
    assert t0==mod(mul(flat(frames[0][4]),eta),R)
    return eta,tau
def inputs(i,rng):
    # Include the 1+r1*q1=0 exceptional case where a naive high-coefficient projection fails.
    c=[rng.randrange(4096) for _ in range(16)]
    e=[rng.randrange(4096) for _ in range(15)]
    r=[rng.randrange(4096),rng.randrange(1,4096)]
    q=[rng.randrange(4096),M.inv(r[1]) if i%2 else rng.randrange(4096)]
    b=add(mul(ms[0].poly,e),mul(q,c))
    a=add(mul(ms[0].poly,c),mul(r,b))
    gamma=rng.randrange(4096)
    H=rng.randrange(4096)
    Y=[[rng.randrange(4096) for _ in range(17)] for _ in range(2)]
    if not (len(a)==18 and len(b)<=17):raise ZeroDivisionError
    D=add([0]+square(a),square(add(b,scale(a,gamma))))
    if any(not any(f.reduce(D)) for f in ms):raise ZeroDivisionError
    fr,leaf=project(a,b,Y)
    return fr,leaf,H,gamma,D,Y
def main():
    rng=random.Random(7617);bad=0;drops=0;n=512;exceptional=0;full_rank=0
    hi_rank={};cw=0
    for i in range(n):
        while True:
            try:frames,leaf,H,gamma,D,Y=inputs(i,rng);break
            except ZeroDivisionError:bad+=1
        mat=matrices(frames,gamma)
        b,q,c,e,g,k,L=mat
        eta,tau=child(frames,leaf)
        h=flat(*frames[0][-1])
        z=join(eta,h,H,tau,mat)
        assert [M.mul(x,x) for x in z]==packed(frames,leaf,H,gamma)
        assert [M.mul(x,x) for x in L]==D
        assert undo(z,mat)==(eta,h,H,tau)
        if join(eta,h,H,tau,mat,True)!=z:drops+=1
        if not pad(k,6)[5]:exceptional+=1
        if i<8:
            images=[]
            for l in range(35):
                y=[0]*35;y[l]=1
                inp=M.trim(y[:28]),M.trim(y[28:32]),y[32],M.trim(y[33:])
                out=join(*inp,mat)
                assert undo(out,mat)==inp
                images.append(out)
            assert rank(images)==35
            full_rank+=1
            sigma=rank([shear([0]*j+[1],c,e,g,k)[0] for j in range(28)])
            hi_rank[sigma]=hi_rank.get(sigma,0)+1
        cw+=1
    assert exceptional>=n//2 and drops==n
    result=dict(VERIFIED=dict(regular=cw,excluded_nonregular=bad,all_field_basis_roundtrips=full_rank*35,
             rank35=full_rank,zero_k5=exceptional,missing_shear_detected=drops,shear_ranks=hi_rank,
             logical_payload_words=35,precise_scope="word-level join only on arbitrary regular inputs, not a gate circuit"),
             PROJECTED=dict(build_eligible=False,physical_Q=None,charged_T=None))
    (HERE/'join.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=="__main__":main()
