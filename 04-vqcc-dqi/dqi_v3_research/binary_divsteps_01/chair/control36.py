# SPDX-License-Identifier: Apache-2.0
"""Positive path of the full fourth-power classifier, independent of orbit discovery."""
from lifts36 import *
from frob36 import mask as form
from archive36 import mul as fieldmul
def inspan(z,cols):
    d={}
    for v in cols:
        while v:
            k=v.bit_length()-1
            if k not in d:d[k]=v;break
            v^=d[k]
    while z:
        j=z.bit_length()-1
        if j not in d:return False
        z^=d[j]
    return True
def run():
    witness=read(ROOT/'receipts/frobdetail36.json')['VERIFIED']['witness']
    inv={form(x):x for x in range(4096)}
    coef={inv[u]:c for u,v,c in witness}
    def sq4(x):
        q=fieldmul(x,x);return fieldmul(q,q)
    reference=towercheck()
    root,eta=reference['field_root'],reference['eta']
    em=[0]*64;em[1]=1
    for i in range(1,6):
        w=1<<i
        em[w]=fieldmul(em[w>>1],root)
        for k in range(w):em[w+k]=em[w]^em[k]
    embed=lambda l,h:em[l]^fieldmul(eta,em[h])
    chart={embed(i,j):(i,j)for i in range(64)for j in range(64)}
    rhs=set(coef.items());rest=set();acts=[];seen=set();pure=[];fixed=0
    for u in coef:
        if u in seen:continue
        r=[];x=u
        while x not in r:r.append(x);x=sq4(x)
        assert len(r)in (1,2,3,6)
        seen.update(r)
        if len(r)in(1,3):
            x=min(chart[z][0]for z in r);v=chart[coef[em[x]]][0]
            pure.append((x,v))
            for z in r:rest.add((z,coef[z]))
            fixed^=one(x,v)
            continue
        x=min(r,key=lambda z:chart[z][1])
        y,a=chart[x];t,v=chart[coef[x]];b=y^a;w=t^v
        rep=a
        if len(r)==2:
            b^=mul(eta0,a);w^=mul(eta0,v)
            assert b in sub and w in sub
            skip=1 if a&1 else 58
        else:
            if F[a]==a:rep+=64
            skip=a&-a
        if b&skip:b^=a;w^=v
        acts.append((rep,v,b,w))
        for g,l,i,j in walk(rep,v,b,w):
            rest.add((embed(i^g,g),embed(j^l,l)))
            rest.add((embed(i,g),embed(j,l)))
    assert rest==rhs and len(rest)==45
    reps,v,b,u=map(list,zip(*acts))
    assert v in list(top_solutions(reps))
    q,cols=cross_solutions(reps,v)
    assert q is not None
    h=0
    for j,(i,x,y,_) in enumerate(cols):
        if b[i]&x or u[i]&y:h|=1<<j
    assert decode(h,cols,len(acts))==(b,u)
    assert inspan(h^q[0],q[1])
    assert tailval(reps,v,q,cols,h)==fixed
    values=propose(reps,v,q,cols,Counter())
    assert image(fixed) in values
    assert matching(np.array([image(fixed)],np.uint64),9).tolist()==[0]
    assert exact_match(fixed,9) is not None
    # Compare each scalar product of the 12-bit circuit against an
    # independent evaluation. All 144 binary basis rows must agree.
    for i in range(12):
        for j in range(12):
            z=0
            for w,x in rest:
                m=form(w)
                if m>>i&1 and m>>j&1:z^=x
            assert z==fieldmul(1<<i,1<<j)
    return dict(positive_length=len(rest),basis=144,projected=reps,subfield_terms=pure,upper=True,mixed=True,final=True,
       null_dimension=len(q[1]),script=sha(Path(__file__)))
if __name__=='__main__':
    r=run();print('VERIFIED',r)
    save('control36',r,scope='Known 45-term positive case through the projected, mixed, quadratic and exact final equations. Independent of whether a 39-term witness exists for other families.')
