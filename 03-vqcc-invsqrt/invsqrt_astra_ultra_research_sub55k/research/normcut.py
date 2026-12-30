# SPDX-License-Identifier: Apache-2.0
"""Search for zero-product sign erasures after the final inverse shift.
Sample inputs are true domain members. Each positive identity needs full validation."""
from common import *
sys.path.insert(0,str(BASE/'work/key4'))
from core import Tape,K,norm_root
from time_span import pack,Lin
from prefix import solve
from itertools import combinations
def witnesses(n=4):
    # For every fixed shift and leading pair, reversal data and records are affine.
    # Up through degree n, weight-n subsets certify on the unrestricted lower bits.
    rows=set()
    for k in range(10):
        w=20-2*k
        for lead in (1,2,3):
            high=lead<<w
            if high>N:continue
            for j in range(0,n+1):
                for B in combinations(range(w),j):
                    y=high|sum(1<<p for p in B)
                    if y<=N:rows.add(y)
    rows.update([1,2,3])
    return np.array(sorted(rows),I)
def observables(x):
    # Record the signal maps without invoking any external runner.
    import inspect,textwrap
    src=inspect.getsource(norm_root.st_norm)
    marker="    for name in ('p8', 'a7', 'b7', 'hm', 'p7', 'a6', 'b6'):"
    assert marker in src
    src=src.replace(marker,"    c.snapshot=(len(c.ops),q.copy(),aux.copy())\n"+marker)
    w=norm_root.__dict__.copy()
    exec(compile(src,'normcut-instrument','exec',dont_inherit=True,flags=__import__('__future__').annotations.compiler_flag),w)
    c=Tape(36);c.tag('NORM');F=w['st_norm'](c,list(range(22)))
    cut,q,aux=c.snapshot
    k=10-((np.bitwise_count((1<<np.array([int(a).bit_length() for a in x],I))-1).astype(I)-1)//2)
    k[k==10]=8
    word=x<<(k*2);word[x<=3]=np.array(norm_root.SMALL_N,I)[x[x<=3]-1]
    s=K.Sim(len(x),36);s.set_word(range(22),word);s.set_word(F,k)
    s.bits[c.fold_e_phase]=np.zeros(len(x),bool);s.run(c.rev(c.ops),0,cut)
    vals={j:pack(s.q[w])for j,w in q.items()if j not in ('1','9')}
    vals.update({j:pack(s.q[w])for j,w in aux.items()if j not in ('a8','b8')})
    assert np.array_equal(s.get_word(range(22),False),x)
    kk=10-((np.array([int(a).bit_length() for a in x],I)-1)//2);kk=np.minimum(9,kk)
    for j in (2,4,5,6,7,8):assert vals[str(j)]==pack((kk>=j)^((kk>=3) if j==5 or j==7 else False))
    return vals
def data(n=2):
    x=witnesses(n);obs=observables(x)
    X={(f'x{j}'):pack((x>>j)&1)for j in range(22)}
    return x,X,obs
def place(X,targets,degree=2):
    g=Lin(X['one'].bit_length(),True);lab=list(X)
    for j in range(1,degree+1):
        for xx in combinations(lab,j):
            v=X['one']
            for x in xx:v&=X[x]
            g.add(v,'*'.join(xx))
    return {t:g.answer(q)for t,q in targets.items()}
def basic():
    x,X,q=data(3);print('n',len(x),'obs',q.keys(),flush=True)
    X['one']=(1<<len(x))-1
    groups=[list(q),['2','4','5','6','a2','b2'],['2','4','5','6','a2','b2','a6','b6'],['2','4','5','6','a2','b2','7']]
    summary=[]
    for group in groups:
        r={}
        for w in ('2','4','5','6'):
            B=dict(X,**{j:q[j]for j in group if j!=w})
            d=place(B,{w:q[w]})[w]
            if d is not None:r[w]=[2,d]
            else:r[w]=[3,place(B,{w:q[w]},3)[w]]
        print(len(group),{k:(None if b is None else (a,len(b)))for k,(a,b)in r.items()},flush=True)
        summary.append(dict(group=group,signs=r))
    write('normcut',dict(witnesses=len(x),groups=summary))
if __name__=='__main__':basic()
