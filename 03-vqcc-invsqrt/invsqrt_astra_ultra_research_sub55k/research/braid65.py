# SPDX-License-Identifier: Apache-2.0
"""Can a different four-product frame expose a quadratic sign from w22?"""
from endpoint65 import *
from collections import Counter
import copy
def present(B,n,fields,z):
    for j,k in enumerate(fields):
        B.add(z[k],(n,k))
        for v in fields[:j]:B.add(z[v]&z[k],(n,k,v))
def test():
    X=rows()
    K=['q21','q20','q19','q18','q17','q16','w21','w22','w23','w24','w25']
    A=np.column_stack([X[k]for k in K])
    _,where=np.unique(A,axis=0,return_index=True)
    data={s:pack(x[where])for s,x in X.items()};M=(1<<len(where))-1
    z=data
    x=[z[k]for k in K[:7]]
    y=[z[k]for k in K[:5]+['w22']]
    z['a0']=lin(x,119)&lin(x,104)
    z['a1']=lin(x,3)&(lin(x,20)^z['a0'])
    z['a01']=z['a0']^z['a1']
    z['a2']=(lin(x,9)^z['a01'])&(lin(x,96)^z['a01'])
    z['a02']=z['a0']^z['a2']
    T=[z['a01'],z['a02'],z['a01']^z['a02']]
    base=Lin(0,True);base.add(M,('now',))
    present(base,'now',K[:8],z)
    present(base,'after',K[:6]+K[7:9],z)
    sets=[]
    for line in (BASE/'scratch/xags65.txt').read_text().splitlines():
        task,p,q,u,v=map(int,line.split())
        if task:continue
        L=lin(y,p)&lin(y,q);R=lin(y+[L],u)&lin(y+[L],v)
        z['p']=L;z['q']=R
        B=copy.deepcopy(base)
        present(B,'via',K[:6]+['w22','p','q'],z)
        answers={i:B.answer(t)for i,t in enumerate(T)if B.answer(t) is not None}
        if answers:
            W=y+[L,R]
            function=next((x for x in space(W,M)(z['w23'])if len(x[1])<=2),None)
            if function is not None:
                sets.append(dict(controls=[p,q,u,v],formula=function,solutions=answers))
    print('cases',len(where),'via rank',len(base.b),'changed',len(sets),str(sets[:1])[:510])
    write('braid65',dict(bins=len(where),XAG=130,solutions=sets))
if __name__=='__main__':test()
