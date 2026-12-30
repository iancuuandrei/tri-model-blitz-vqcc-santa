# SPDX-License-Identifier: Apache-2.0
"""Retire a data bit inside rather than after a quotient digit. Repair its
temporary products using other active quotient coordinates at later cuts."""
from switch65 import *
from collections import defaultdict
def plan():
    X=rows()
    ks=sorted(X)
    A=np.column_stack([X[k] for k in ks])
    _,where=np.unique(A,axis=0,return_index=True)
    data={s:pack(x[where])for s,x in X.items()};M=(1<<len(where))-1
    groups={
        'neww23':['q17','q19','q20','q21','w20','w21','w22','w23'],
        'neww24':['q17','q19','q20','q21','w20','w21','w22','w23','w24'],
        'rest18':['q17','q18','w20','w21','w22','w23','w24','w25'],
        'rest19':['q17','q18','q19','w20','w21','w23','w24','w25'],
        'rest20':['q17','q18','q19','q20','w20','w21','w23','w24','w25'],
        'fullq':['q17','q18','q19','q20','q21','w20','w21','w23','w24'],
        'back22':['q15','q16','q17','q18','q19','q20','q21','w21','w22']}
    valid=json.loads((BASE/'receipts/switch65.json').read_text())['cases']
    def mk(b,n,t):
        for r,q in enumerate(t):
            b.add(data[q],(n,q))
            for a in t[:r]:b.add(data[q]&data[a],(n,q,a))
    best=[]
    for t,name in enumerate(('w23','q19')):
        base=Lin(0,True);base.add(M,('neg',))
        sets=['neww23','neww24','rest18'] if t==0 else []
        for g in sets+['rest19','rest20','fullq','back22']:mk(base,g,groups[g])
        val=[c for c in valid if c['task']==t and c['first']==1 and c['last']==2]
        X=[data[k]for k in Xcols()[t]];pos=2 if t else 3
        norm=[]
        for c in val:
            _,p,q,a,b=map(int,c['input'].split());s=c['s']
            A=lin(X,p)&lin(X,q);B=lin(X+[A],a)&lin(X+[A],b)
            z=X[pos];A^=z if s&1 else 0;B^=z if s&2 else 0
            CC=X[:pos]+X[pos+1:]+[A,B]
            lf,pr=c['final']
            v=z if c['overwrite'] else 0
            for j in lf:v^=CC[j]if j>=0 else M
            for k,l in pr:v^=lin(CC,sum(1<<j for j in k))&lin(CC,sum(1<<j for j in l))
            assert v==data[name]
            handled=[base.answer(z) if not c['overwrite']else [],base.answer(A),base.answer(B)]
            if None in handled:continue
            cnt=sum(map(len,handled));late=sum(any(r[0]=='back22' for r in h) for h in handled)
            alt=dict(task=t,gates=[p,q,a,b],offset=s,overwrite=c['overwrite'],final=c['final'],corrections=handled,score=cnt+6*late)
            norm.append(alt)
        norm.sort(key=lambda c:c['score'])
        print(name,len(norm),'of',len(val),'example',norm[:1])
        best.append(norm)
    write('endpoint65',dict(bins=len(where),steps=groups,results=best))
if __name__=='__main__':plan()
