# SPDX-License-Identifier: Apache-2.0
"""Attempt the remaining two conditional sign repairs on later prefix wires."""
from endpoint65 import *
def roll():
    X=rows()
    ks=sorted(X)
    A=np.column_stack([X[k] for k in ks])
    _,where=np.unique(A,axis=0,return_index=True)
    data={s:pack(x[where])for s,x in X.items()};M=(1<<len(where))-1
    z=data
    d18=('q17','w20','w21','w22','w23','w24','w25')
    x=[z[k] for k in d18]
    n0=lin(x,43)&x[4];n1=(lin(x,87)^n0)&lin(x,96)
    g=n0^n1;h=n0^((lin(x,59)^g)&lin(x,28))
    x0=x+[g,h]
    out=lin(x,87)^(lin(x0,177)&lin(x0,178))^(lin(x,88)&lin(x,96))^(x[6]&h)
    assert out==z['q18']
    ba=('q17','q18','q19','w20','w21','w23','w24','w25')
    bb=ba+('q20',)
    e=('q15','q16','q17','q18','q19','q20','q21','w21','w22')
    z['U']=(z['q18']^z['w24']^z['w25'])&(z['q19']^z['w24'])
    x=[z[k]for k in ('q21','q20','q19','q18','q17','q16','w21')]
    z['a0']=lin(x,119)&lin(x,104)
    z['a1']=lin(x,3)&(lin(x,20)^z['a0'])
    z['a01']=z['a0']^z['a1']
    z['a2']=(lin(x,9)^z['a01'])&(lin(x,96)^z['a01'])
    z['a02']=z['a0']^z['a2']
    x=[z[k]for k in ('q18','w21','w22','w23','w24','w25')]
    z['A']=(x[4]&(x[3]^x[5]))^x[2];z['B']=(lin(x,31)&lin(x,44))^x[2]
    v=d18+('q18',)
    groups=[('rest18',v),('rest19',ba),('rest20',bb),
        ('fullq',tuple(n for n in bb if n!='w25')+('q21',)),
        ('pre19',v+('A','B')),('early',ba+('A','B')),
        ('at20',bb+('U',)),('back22',e),
        ('at_top',e+('a01','a02')),
        ('at_top1',e[:-1]+('a0','a1')),
        ('flip23',e[:-2]+('w22','w23'))]
    def mk(b,n,t):
        for r,q in enumerate(t):
            b.add(data[q],(n,q))
            for a in t[:r]:b.add(data[q]&data[a],(n,q,a))
    result={}
    for name,F,sets in [('q18',[g,h,g^h],groups),('w22',[z['a01'],z['a02'],z['a01']^z['a02']],[groups[7],groups[-1]])]:
        base=Lin(0,True);base.add(M,('neg',));ans={}
        for n,T in sets:
            mk(base,n,T)
            for i,f in enumerate(F):
                solution=base.answer(f)
                if i not in ans and solution is not None:ans[i]=dict(first=n,rep=solution)
        print(name,len(base.b),[(i,t['first'],len(t['rep']))for i,t in ans.items()])
        result[name]=ans
    write('seven65',dict(bins=len(where),steps=groups,results=result))
if __name__=='__main__':roll()
