# SPDX-License-Identifier: Apache-2.0
"""Exclude a nine-product separate Q11 synthesizer.
Enumerate every 4-dimensional subspace of the 8 linear input forms once.
A 3-AND output whose degree is four has a product of four linear forms
as its homogeneous part, modulo all degree <=3 functions.
"""
from centre_bound import *
from collections import Counter
def echelon(cols):
    piv={}
    for s in cols:
        while s:
            k=s.bit_length()-1
            if k not in piv:piv[k]=s;break
            s^=piv[k]
    # Build a lookup map for quotienting by this space, one byte at a time.
    def slow(v):
        for i in sorted(piv,reverse=True):
            if (v>>i)&1:v^=piv[i]
        return v
    dim=max(x.bit_length()for x in cols)
    units=[slow(1<<k)for k in range(dim)]
    rows=[]
    for j in range(0,dim,8):
        tab=[0]
        for x in units[j:j+8]:tab+=[y^x for y in tab]
        rows.append(tab)
    def red(v):
        out=0
        for t in rows:out^=t[v&255];v>>=8
        return out
    return red
def spaces4():
    for piv in combinations(range(8),4):
        opt=[[(1<<i)]for i in piv]
        for row,i in enumerate(piv):
            for j in range(i+1,8):
                if j not in piv:opt[row]+=[x^(1<<j)for x in opt[row]]
        for a in opt[0]:
            for b in opt[1]:
                for c in opt[2]:
                    for d in opt[3]:yield a,b,c,d

def audit():
    data=json.loads((HERE/'centre_bound.json').read_text())
    adr=np.array(data['addresses'],np.int64);out=np.array(data['values'],np.int64)
    lin=[bits((adr>>i)&1) for i in range(8)]
    one=(1<<len(adr))-1
    cum=[0]
    for v in lin:cum+=[x^v for x in cum]
    all3=[one]
    for order in range(1,4):
        for group in combinations(lin,order):
            s=one
            for v in group:s&=v
            all3.append(s)
    red=echelon(all3)
    targets=[0]
    for i in range(7):
        a=red(bits((out>>i)&1));targets+=[v^a for v in targets]
    nonzero=set(targets)-{0};assert rank(all3)==93 and len(nonzero)==127
    planes=0;hits=[]
    for a,b,c,d in spaces4():
        planes+=1
        z=red(cum[a]&cum[b]&cum[c]&cum[d])
        if z in nonzero:hits.append([targets.index(z),a,b,c,d])
    assert planes==200787
    lower=9 if hits else 10
    result=dict(planes=planes,forced=len(out),degree3_dimension=rank(all3),tested_combinations=len(nonzero),hits=hits,
        min_products=lower,same_accounting_as_centre_bound=True,
        optimistic_score_if_separate=35*(data['ledger']+data['phase']+lower),
        optimistic_score_after_transfer_of_one_product=35*(data['ledger']+data['phase']+lower-1))
    print(result,flush=True);save('planes.json',result)
if __name__=='__main__':audit()
