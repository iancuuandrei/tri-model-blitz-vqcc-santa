# SPDX-License-Identifier: Apache-2.0
"""Joint inexpensive measurement repairs using both sides of the endpoint."""
from endpoint65 import *
import copy
def plan():
    X=rows()
    ks=sorted(X)
    A=np.column_stack([X[k] for k in ks])
    _,where=np.unique(A,axis=0,return_index=True)
    data={s:pack(x[where])for s,x in X.items()};M=(1<<len(where))-1
    ba=('q17','q18','q19','w20','w21','w23','w24','w25')
    bb=ba+('q20',)
    e=('q15','q16','q17','q18','q19','q20','q21','w21','w22')
    # The temporary used to restore q20 and the temporaries for w22.
    z=data
    z['U']=(z['q18']^z['w24']^z['w25'])&(z['q19']^z['w24'])
    x=[z[k]for k in ('q21','q20','q19','q18','q17','q16','w21')]
    z['a0']=lin(x,119)&lin(x,104)
    z['a1']=lin(x,3)&(lin(x,20)^z['a0'])
    z['a01']=z['a0']^z['a1']
    z['a2']=(lin(x,9)^z['a01'])&(lin(x,96)^z['a01'])
    z['a02']=z['a0']^z['a2']
    groups=[
        ('rest19',ba),
        ('rest20',bb),
        ('fullq',tuple(n for n in bb if n!='w25')+('q21',)),
        ('back22',e),
        ('at20',bb+('U',)),
        ('at_top',e+('a01','a02')),
        ('at_top1',e[:-1]+('a0','a1')),
        ('flip23',e[:-2]+('w22','w23'))]
    valid=json.loads((BASE/'receipts/switch65.json').read_text())['cases']
    def mk(b,n,t):
        for r,q in enumerate(t):
            b.add(data[q],(n,q))
            for a in t[:r]:b.add(data[q]&data[a],(n,q,a))
    best=[]
    X=[data[k]for k in Xcols()[1]];pos=2
    table=[c for c in valid if c['task']==1 and c['first']==1 and c['last']==2]
    base=Lin(0,True);base.add(M,('neg',))
    hist={}
    for n,features in groups:
        mk(base,n,features)
        out=[]
        for c in table:
            _,p,q,a,b=map(int,c['input'].split());s=c['s']
            A=lin(X,p)&lin(X,q);B=lin(X+[A],a)&lin(X+[A],b)
            z=X[pos];A^=z if s&1 else 0;B^=z if s&2 else 0
            for m in (1,2,3):
                V=lin([A,B],m);last=base.answer(V)
                if last is None:continue
                data['held']=V
                line=copy.deepcopy(base)
                mk(line,'first',ba+('held',))
                for q0 in [i for i in (1,2,3)if i!=m]:
                    early=line.answer(lin([A,B],q0))
                    if early is not None:
                        out.append(dict(gates=[p,q,a,b],offset=s,overwrite=c['overwrite'],final=c['final'],first=q0,last=m,repairs=[early,last],score=len(early)+len(last)))
        hist[n]=[len(base.b),len(out)]
        print(n,hist[n])
        if out:
            best=sorted(out,key=lambda a:a['score'])[:20];break
    print(str(best[:1])[:650])
    write('extend65',dict(bins=len(where),steps=groups,results=best,hist=hist))
if __name__=='__main__':plan()
