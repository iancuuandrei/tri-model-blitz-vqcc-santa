# SPDX-License-Identifier: Apache-2.0
"""Lower bounds for the fixed continued-root and direct NR row interfaces.
All d-only functions are granted free. This does not assume particular adders.
"""
from pathlib import Path
import numpy as np,sys,json,hashlib
from sweep import Spec,trace,N,check
from fractions import Fraction
def rank(cols):
    piv={}
    for v in cols:
        while v:
            p=v.bit_length()
            if p not in piv:piv[p]=v;break
            v^=piv[p]
    return len(piv)
def witness(m,bins=0):
    # k=0 only. Repeatable legal witnesses, 128 per populated bin.
    x=[]
    b=9-m
    for d in range((2<<m)+1,4<<m,2):
        lo=max(1<<20,((d-1)<<b)**2-2*bins);hi=min(N,((d+1)<<b)**2-1-2*bins)
        if lo>hi:break
        x.extend(lo+((j*2654435761+8731*j*j+117*d)%(hi+1-lo)) for j in range(128))
    return np.array(x,dtype=np.int64)
def pack(x):
    # Exact quotient of feature space by the span of every d-indicator.
    x=x.reshape(-1,128)
    return int.from_bytes(np.packbits((x^x[:,:1])&1),'little')
def word(z,w):return [pack(z>>i) for i in range(w)]
def wrap(x,w):return (x+(1<<(w-1)))%(1<<w)-(1<<(w-1))
def rows(start,width,count,trial,neg):
    left=width;r=start;history=[];res=[]
    A=word(r,width);q=0
    for j in range(count):
        s=(r<0).astype(np.int64)
        q=2*q+((s^neg) if j==0 else (s^1^neg))
        if j==count-1:break
        history.append(pack(s))
        y=trial(j,s)
        left-=1
        r=wrap(r-(1-2*s)*y,left)
        B=history+word(r,left)
        p0=rank(A);p1=rank(B);both=rank(A+B)
        res.append(dict(row=j+1,width=left,input=p0,output=p1,joint=both,forward=both-p0,reverse=both-p1))
        A=B
    return wrap(q,count),res
def prove(path):
    data=json.loads((path/'build.json').read_text())
    s=Spec(**data['spec']);m=s.m;dd=s.dd;b=9-m;out=26-m
    x=witness(m,s.bins);u,_=trace(s,x)
    k,n,d,D0,p0,U,y,off=u.T
    assert np.all(n==x) and np.all(k==0) and np.all(d.reshape(-1,128)==d.reshape(-1,128)[:,:1])
    a=d<<b;delta=n-a*a
    allrows={}
    def div(z,width,dw,g,ct,rule,neg):
        def step(j,sign):
            l=width+g-dw-2-j
            if l>=0:return d<<l
            c=(d>>(-l-1))&1
            if l==-1 and rule in (1,4):c=sign
            if l==-2 and rule==4:c=1-sign
            return (d>>-l)+c
        return rows(z<<g,width+g,ct,step,neg)
    if s.mode==6:
        width=23-m+s.g1
        def square(j,sign):
            sh=2*m+6-width+j
            assert sh>=0 and s.r1==1
            K=((1<<(m+2))-1)**2
            t=K if not sh else (K+(1<<(sh-1)))>>sh
            for i in range(1,m+2):
                for h in range(min(i,m)):
                    e=i+h+2-sh
                    if e>=-1:t=t-(((1 if i>=m else d>>(i+1)&1)^(d>>(h+1)&1))<<max(e,0))
            return t
        p,allrows['DIV_SQUARED']=rows(delta<<s.g1,width,out,square,1)
    else:
        if dd:D,allrows['DIV1_DD']=div(delta,23-m,m+2,s.g1,out,s.r1,1)
        else:
            width=22-m+s.g1;B=a<<s.f;ref=None
            def step(j,sign):
                nonlocal B,ref
                l=b-1-j;e=2*l+s.g1;w=1<<(s.f+l)
                t=((2*B+(1-2*sign)*w)*w+(1<<(2*s.f-s.g1-1)))>>(2*s.f-s.g1)
                if e<0:
                    aa=(B>>(s.f-l-s.g1-2))&1;bb=(B>>(s.f-l-s.g1-3))&1
                    h=aa
                    if e in (-3,-4):ref=sign;h=sign
                    elif e< -4 and s.r1==3:h=np.where(sign==ref,bb,aa)
                    t=((2*B*w)>>(2*s.f-s.g1))+h
                B=B+(1-2*sign)*w
                return t
            D,allrows['DIV1_CR']=rows(delta<<s.g1,width,out-1,step,1)
        assert np.array_equal(D,D0)
        p,allrows['DIV2']=div(D,out,m+2,s.g2,out,s.r2,0)
    assert np.array_equal(p,p0)
    totals={k:[sum(row[key] for row in rs) for key in ('forward','reverse')] for k,rs in allrows.items()}
    lower=sum(map(sum,totals.values()))
    other=sum(f+r for name,l,peak,f,r in data['stages'] if name not in totals)
    # Use the exact LP upper bound on margin, not just this circuit's rounded angles.
    import math
    nrot=data['lp']['rotations']
    upper=float(Fraction(data['lp']['exact_upper']))
    rotmin=nrot/4*(.56*math.log2(2**64*nrot/(math.pi*upper))+5.3)
    q=data['Q'];ext=other+rotmin+data['direct_T']/4
    lim=61334.677085/q-ext
    z=dict(design=path.name,witness_rows=len(x),distinct_inputs=len(np.unique(x)),witness_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
           scope='Fixed remaining stages and phase basis, fixed clean NR row boundaries, arbitrary functions of d free. No inter-row garbage.',
           rank_by_stage=totals,rank_floor_products=lower,remaining_products=other,rotation_charge_floor=rotmin,required_divider_below=lim,
           score_lower_bound=(ext+lower)*q,rows=allrows)
    (path/'rank.json').write_text(json.dumps(z,indent=2)+'\n')
    print(path.name,totals,lower,other,round(lim,3),round(z['score_lower_bound'],3),check(),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:prove(Path(name))


