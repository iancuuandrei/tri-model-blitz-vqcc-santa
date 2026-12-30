# SPDX-License-Identifier: Apache-2.0
"""R5. Destructive rational splitting with the R4 parity decomposition of D and no moment update.
Data order is N,D on entry and N', b,v,a,u,C on exit. All root choices above degree 3 are fixtures.
"""
from pathlib import Path
import sys
from collections import Counter
home=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(home.parent/'pair_council_04'/'chair'))
from q2chain import (ad, DomainF3, Fused, max_block, live, count, oracle)
interpolation=ad["interpolation"]
SQ=ad["SQ"]

def fifth(w,d,s,p,back):
    # E=X+e. Absorb the implicit monic p^2 in D1 before paying its measurement.
    x,y,e=d[2:]
    if not back:
        w.linear(s,SQ);w.linear(p,SQ)
        w.add(p,d[1]);w.add(s,y)
        w.product(s,0,e,0,target=x)
        w.linear(s,SQ,True);w.linear(p,SQ,True)
        w.product(s,0,y,0,target=x)
        for i in (0,1):
            for k,z in enumerate(d[i]):
                w.measure(z)
                for a,b in ad["charges"](1)[k]:
                    w.pay(p[a],d[2+i][b])
                    if i:w.pay(s[a],d[2][b])
                if not i:
                    for a,b in ad["p_squared_sign"]()[k]:w.pay(p[a],e[b])
                w.finish_measure()
    else:
        w.odd_even(d,s,p,True,3)

def correct(w,F,ext,a,b,u,v):
    # gamma = (b u + a v) + (u+v) X. Add gamma E + (u+v) R1 into F.
    if len(F)==1:
        w.add(u,F[0]);w.add(v,F[0])
        return
    R0,R1=ext[:2]
    E=ext[2:];ell=len(E)
    assert ell+2==len(ext)==len(F)
    t=w.product(b,0,u,0)
    w.product(a,0,v,0,target=t)
    w.add(v,u)
    w.add(t,F[ell]);w.add(u,F[ell+1])
    w.product(u,0,R1,0,target=F[0])
    rows,G=interpolation(ell)
    for x,y,z in rows:
        w.cxmul(u,t,x)
        for i in range(1,ell):w.cxmul(E[i],E[0],y[i])
        w.distribute(t,E[0],F[:ell],z)
        for i in range(1,ell):w.cxmul(E[i],E[0],y[i])
        w.cxmul(u,t,x)
    w.distribute(u,E[-1],F[:ell+1],G)
    w.add(v,u)
    w.erase(t,[],[(b,u,1),(a,v,1)])

def charge(r,ab,back):
    # Independent count of mid-level products. No charge attributed to a missing oracle.
    if r==3:return (839 if back else 797)+2*42+234+288+int(back)
    m=r-2;ell=m-2;h=(ell-1)//2
    B=max_block(r,36 if ab else 24)
    keep=ab and 876-live(r)>=48
    ceil=lambda x,y:(x+y-1)//y
    # low two N slots become T, gamma correction uses ell+1 evaluations and three products.
    if not back:
        split=3*h+2+int(ab)
        divN=3*(m//2)+2
        merge=ell+ceil(ell,max_block(r,12))+int(not keep)
    else:
        split=3+ell+ceil(h,B)+ceil(h+1,B)
        divN=m+ceil(m,max_block(r,12 if ab else 0))
        merge=3*h+2+1+int(ab and not keep)
    return 42*(split+divN+merge+3+ell+4)+234+(159 if ab else 288+int(back))

def rational(t,n,r,back,lo,lib,ab):
    assert len(t)==2*r and (not ab or r>=9)
    m=r-2;B=max_block(r,36 if ab else 24)
    keep=ab and 876-live(r)>=48
    extras=Counter()
    peak=0
    if r==3 and not back:
        z,part=DomainF3(t[r:],n).solve(False)
        t=t[:r]+z
        extras.update(part["ops"]);peak=part["Q"]
    w=Fused(t,n,r)
    w.boundary=live(r)
    if not back:
        N=w.words[:r];d=w.words[r:]
        if r==3:
            first,second,rem=d
            ext=[rem]
            s,p=first,second
        else:
            first,second=w.alloc(12),w.alloc(12)
            oracle(w,lib,d,[first,second],lo,r,n,ab,False)
            if ab:
                a,b=first,second
                p=w.product(a,0,b,0);w.add(a,b);s=b
            else:s,p=first,second
            if r==5:fifth(w,d,s,p,False)
            else:w.odd_even(d,s,p,False,B)
            ext=d[2:]
        # N is not monic. Cancel the two implicit leading additions of the R4 primitive.
        w.add(s,N[-1]);w.add(p,N[-2]);w.divide(N,s,p,False)
        F=N[2:]
        if ab:
            w.add(a,b)
            if not keep:w.erase_p(p,a,b)
        # T1 = U+V and T0 = b U + a V. Reorder the *amplitudes* after the old converter.
        packet=[first,second,N[1],N[0]]
        w.convert(packet,False,"ab" if ab else "sp",n)
        if ab:a,b,v,u=packet
        else:b,u,a,v=packet
        w.two_values(ext,a,b,u,v,False)
        correct(w,F,ext,a,b,u,v)
        if r>3:
            if not keep:p=w.product(a,0,b,0)
            w.add(a,b);w.merge(ext,b,p,max_block(r,12));w.add(a,b)
            w.erase_p(p,a,b)
        out,bill=w.finish(F+[b,v,a,u]+ext)
    else:
        F=w.words[:m];b,v,a,u=w.words[m:m+4];ext=w.words[m+4:]
        if r>3:
            p=w.product(a,0,b,0);w.add(a,b)
            w.divide(ext,b,p,False)
            w.add(a,b)
            if not keep:w.erase_p(p,a,b)
        correct(w,F,ext,a,b,u,v)
        w.two_values(ext,a,b,u,v,True)
        packet=[a,b,v,u] if ab else [b,u,a,v]
        w.convert(packet,True,"ab" if ab else "sp",n)
        N=[packet[3],packet[2]]+F
        if ab:
            if not keep:p=w.product(a,0,b,0)
            w.add(a,b);s=b
        else:s,p=packet[:2]
        w.merge(N,s,p,max_block(r,12 if ab else 0))
        w.add(s,N[-1]);w.add(p,N[-2])
        if r>3:
            d=[w.alloc(12),w.alloc(12)]+ext
            if r==5:fifth(w,d,s,p,True)
            else:w.odd_even(d,s,p,True,B)
            if ab:w.add(a,b);w.erase_p(p,a,b)
            oracle(w,lib,d,packet[:2],lo,r,n,ab,True)
        else:d=packet[:2]+ext
        out,bill=w.finish(N+d)
        if r==3:
            z,part=DomainF3(out[r:],n).solve(True)
            out=out[:r]+z
            extras.update(part["ops"]);peak=part["Q"]
    ops=Counter(bill["ops"])+extras
    assert count(ops)==charge(r,ab,back),(r,back,ab,count(ops),charge(r,ab,back))
    return out,ops,max(peak,bill["Q"])
