"""Restricted trace certificate for the exact Q36 correction, not a lower bound for all circuits."""
from run import *

def rank(cols):
    piv={}
    for values,n in cols:
        for i in range(n):
            col=int.from_bytes(np.packbits((values>>i)&1,bitorder='little'),'little')
            while col:
                j=col.bit_length()-1
                if j not in piv:
                    piv[j]=col
                    break
                col^=piv[j]
    return len(piv)

def bound():
    x=np.arange(1,65537,dtype=np.int64)
    k,q,p,u,_,_=numeric(x)
    g=traces(p)
    C=(u>>8)-(p>>7)
    assert C.min()>=0 and C.max()<=13
    base=[(p,19),(q&127,7),(np.minimum(k,7),3),(np.ones_like(x),1)]
    end=[(u,20)]+base[1:]
    sums=[(v,11) for v in g]
    rb=rank(base);re=rank(end)
    r=rank(base+end+sums+[(C,4)])
    assert (rb,re,r)==(30,31,76)
    c,P=vt.build(36);c.variant='root';F=saturate(c,P)
    at=len(c.ops);U=variants['q36'][1](c,P)
    s=K.Sim(len(x),36,seed=32773)
    s.set_word(P,p);s.set_word(V,q&127);s.set_word(F,np.minimum(k,7))
    before=s.q.copy()
    marks=[(j,key)for j,key,_ in c.tags if j>=at]+[(len(c.ops),'END')]
    check={'T_LOW':g[0],'PAIR0':g[1],'PAIR2':g[2]}
    visits=[]
    for rev in (False,True):
        for (i,key),(j,_) in list(zip(marks,marks[1:]))[::-1 if rev else 1]:
            def ck():
                if key in check:
                    assert np.array_equal(s.get_word(c.pair_accumulator),check[key]&2047)
                    visits.append([key,rev])
                if key=='LIFT_IN':
                    assert np.array_equal(s.get_word(c.pair_carry),C)
                    visits.append([key,rev])
            if rev:ck()
            s.run(c.rev(c.ops[i:j]) if rev else c.ops[i:j])
            if not rev:ck()
        if not rev:
            assert np.array_equal(s.get_word(U),u&1048575)
            assert not s.q[c.free].any() and np.array_equal(s.q[V+F],before[V+F])
    assert np.array_equal(s.q,before) and not s.sign.any() and not s.ang.any()
    proof=json.loads((HERE/'q36/cost.json').read_text())
    required=2*r-rb-re
    outside=proof['correction']['other_arithmetic']+proof['phase']
    result=dict(domain_witness=[1,len(x)],input_rank=rb,output_rank=re,combined_rank=r,
                visits=visits,forward_minimum=r-rb,reverse_minimum=r-re,minimum=required,
                strict_budget=58000/36-outside,conditional_score_floor=36*(required+outside),
                assumes='Clean endpoints. All three eleven-bit sums and four carry digits exposed in both directions. Other costs and phase fixed.')
    (HERE/'bounds.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':bound()
