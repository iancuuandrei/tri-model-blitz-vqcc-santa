"""Check alternative payments of the t12 cross term at the earlier q19 exit.
Uses the independent max_sign input census. Assumes endpoint.py, before rewrites.
"""
from pathlib import Path
import numpy as np
from itertools import combinations
import json,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'fusion36'))
from oracle import words
from formulae import w22
def gf2fit(target,groups):
    mask=(1<<len(target))-1
    pack=lambda a:int.from_bytes(np.packbits(a&1,bitorder='little').tobytes(),'little')
    table={}
    names=[]
    def rem(v,s):
        while v and v.bit_length()in table:
            u,r=table[v.bit_length()]
            v^=u
            s^=r
        return v,s
    for where,group in groups.items():
        cols={k:pack(v)for k,v in group.items()}
        for k in range(3):
            for idx in combinations(cols,k):
                p=mask
                for a in idx:p&=cols[a]
                r,l=rem(p,1<<len(names))
                if r:
                    table[r.bit_length()]=(r,l)
                    names.append((where,' '.join(idx)if idx else '1'))
    rem0,l=rem(pack(target),0)
    return dict(rank=len(names),fit=rem0==0,terms=[a for i,a in enumerate(names)if (l>>i)&1]if not rem0 else [])
def run():
    data=np.load(here.parent/'max_sign/cuts.npz')
    q0=data['div'].astype('int32')
    y0=data['target'].astype('int32')
    s0=data['sign'].astype('int32')
    n,ids=np.unique(q0|(y0<<7)|(s0<<17),return_index=True)
    q=n&127; y=(n>>7)&1023; s=n>>17; t=y>>9; d=257+2*q
    k,qv,P,U,Y,R=words(ids+1,'root')
    w=lambda j:Y>>(j-1)&1
    assert np.array_equal(qv,q+128) and np.array_equal(w(21),1-s)
    X=[q>>j&1 for j in range(6,0,-1)]+[1-s]
    def lin(I):
        a=0
        for i in I:a^=X[i]if i!=-1 else 1
        return a
    for r in w22['gates']: X.append(lin(r['left'])&lin(r['right']))
    g=lin(w22['outputs'][0]);h=g^s
    assert np.array_equal(g,w(22))
    assert np.array_equal(w(25),1^((q>>6)&1)^(((q>>5)&1)&w(24)))
    B=((y^(511*s))+d)&1023
    # q18,... are the *original* divisor coordinates. At emission of HMR(t),
    # q20 and q21 have not yet been restored. J has become q19, q has A.
    v={f'q{15+i}':(q>>i)&1 for i in range(7)}
    early={f'q{15+i}':(q>>i)&1 for i in range(5)}
    early.update({f'w{i}':w(i)for i in [21,23,24,25]})
    A=g^(w(24)&(w(23)^w(25)))
    early['A']=A
    before=dict(v,s=s,t=t)
    after=dict(v,h=h,b9=B>>9)
    target=s*g
    a0=gf2fit(target,{'before':before,'after':after})
    a1=gf2fit(target,{'q19':early})
    a2=gf2fit(target,{'q19':early,'before':before,'after':after})
    # Co-resident signals at the join HMR give a known one-CCZ fallback.
    assert np.array_equal(target,(A&(1^w(21)))^(w(24)&(w(23)^w(25))&(1^w(21))))
    # Additional valid cut during q20 reconstruction, before undoing q21.
    later={**early,'q20':v['q20']}
    del later['A']
    a3=gf2fit(target,{'q19':early,'q20':later,'before':before,'after':after})
    # Liberal grants on both sides, plus all divisor and carry columns
    # simultaneously during the adder. Signals across time are free within a group.
    Ylow={f'Y{j}':y>>j&1 for j in range(10)}
    Blow={f'B{j}':B>>j&1 for j in range(10)}
    Z=y^(511*s)
    mid={**v,**Blow}
    for j in range(10):
        mid[f'Z{j}']=(Z>>j)&1
        mid[f'C{j}']=(((Z&((1<<j)-1))+(d&((1<<j)-1)))>>j)&1
    a4=gf2fit(target,{'q19':early,'q20':later,'before':{**before,**Ylow},'after':{**after,**Blow},'mid':mid})
    out=dict(legal=len(q0),unique=len(n),only_sign_frames=a0,early=a1,early_and_frames=a2,with_q20=a3,relaxed_adder=a4,
       conditional_fallback='s*g = (1 ^ w21)*A ^ (1 ^ w21)*w24*(w23 ^ w25)',nonzero=int(target.sum()),
       ccZ_nonzero=int((w(24)&(w(23)^w(25))&s).sum()))
    (here/'join.json').write_text(json.dumps(out,indent=2)+'\n')
    print([(a['rank'],a['fit'],len(a['terms']))for a in (a0,a1,a2,a3,a4)])
    print(next((a['terms']for a in (a1,a2,a3,a4)if a['fit']),None))
if __name__=='__main__':run()

