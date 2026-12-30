"""Falsifiable budgets for the direct folded multiplier, and rank checks."""
from fold import fold,stored,ROOT
import numpy as np, json,itertools
def rank(values):
    piv={}
    for v,n in values:
        for i in range(n):
            col=int.from_bytes(np.packbits((v>>i)&1,bitorder='little'),'little')
            while col:
                j=col.bit_length()
                if j not in piv:piv[j]=col;break
                col^=piv[j]
    return len(piv)
def trace(p,a,k,r,order,n,project):
    # G0 comes from the high six bits and P mod 64.  The unrounded expression is
    # 2.25 + .75 a^2 + 5a^3/65536 - 127*3a/256 + 3aK/128 - r.
    g=((147456+49152*a*a+5*a*a*a-97536*a)>>9)-128*r+256*(p&63)
    cols=[(g,n)]
    for i in order:
        g=g+((k>>i)&1)*(3*a<<i)
        cols.append((g,n))
    result=2*p-2*(p&63)+2*(g>>8)+r
    assert np.array_equal(result,fold(p,'661'))
    return cols if not project else [(g>>(i+1),n-i-1) for i,(g,_) in enumerate(cols)]
def main():
    db=stored()[:65536]
    q=db['q'].astype(np.int64);k=db['k'].astype(np.int64)
    p=db['p5'].astype(np.int64)^np.maximum(0,k-7)
    a=2*(p>>13)+1;w=(p>>6)&127;r=w&1
    u=fold(p,'661')
    base=[(p,19),(q,7),(np.minimum(k,7),3),(np.ones_like(p),1)]
    end=[(u,20),(q,7),(np.minimum(k,7),3),(np.ones_like(p),1)]
    fixed=182.75+516.5+415.25+131.5
    charge=json.loads((ROOT/'fold.json').read_text())[0]['charge']
    result=dict(sample=len(p),fixed=fixed,charge=charge,room_all=58000/36-fixed-charge,room_if_scale10=58000/36-fixed-charge-10,base_rank=rank(base),end_rank=rank(end),variants=[])
    for n in [14,15,16,19]:
        for order,proj in [(range(7),False),(range(7),True),(range(6,-1,-1),False)]:
            cols=trace(p,a,w,r,order,n,proj)
            # P and U both present in the union, even with no visible intermediate lift.
            tot=rank(base+end+cols)
            lower=2*tot-rank(base)-rank(end)
            result['variants'].append(dict(n=n,order=list(order),project=proj,rank=tot,min_products_if_clean_both_ends=lower,min_with_arbitrary_reverse=2*tot-rank(base)-37,projected_score_if_scale10=36*(fixed+charge+10+lower)))
    print(json.dumps(result,indent=2));(ROOT/'budget.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
