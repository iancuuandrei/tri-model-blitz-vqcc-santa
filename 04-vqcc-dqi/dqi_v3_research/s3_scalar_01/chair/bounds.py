# SPDX-License-Identifier: Apache-2.0
"""Regular-branch transfer screen, explicit cost grammar. No global
claim for algorithms outside the listed formulas and 42-T tariff."""
from functools import cache
from front import *
def grow(r,m):
    # j-coefficient vector times a degree-one polynomial. Only positions
    # below m are relevant. At m=1, use a single scalar product.
    return sum(1 if m==1 else min(j,m)+1 for j in range(1,r+1))
def join(k,m,mode):
    direct=2*k*m
    best=(direct,'rank-one',0)
    if k==1:return best
    for i in range(1,k):
        a,b=i-1,k-i-1
        p=min(m-1,max(a,b-1));q=min(m-1,max(a-1,b))
        # Two-output matrix polynomial with column bounds p,q.
        fee=0 if mode=='free' else 2*(grow(a,m)+grow(b,m))
        common=2*(2*m+p+q)
        best=min(best,(fee+common,'poly',i))
        if mode!='plain':
            # Split the source into two adjacent halves. The high term
            # of an odd length, when held separately, costs 4 products.
            h,r=divmod(m,2)
            glued=min(7*(h+r+max(p,q)),7*(h+max(p,q))+4*r)
            best=min(best,(fee+glued,'paired',i))
    return best
@cache
def dp(n,mode):
    if n==1:return 0,0,'leaf',0
    return min((dp(k,mode)[0]+dp(n-k,mode)[0]+p,k,name,j)
               for k in range(1,n) for p,name,j in [join(k,n-k,mode)])
def tree(n,mode):
    v,k,name,j=dp(n,mode)
    if not k:return 1
    return [k,n-k,name,j,tree(k,mode),tree(n-k,mode)]
def schedule(n,mode):
    t=dp(n,mode)[0]
    return dict(per_sweep_products=t,four_sweeps_T=4*42*t,root=tree(n,mode))
def check():
    # Verify the polynomial combination of consecutive remainders for
    # every (block, truncation, central pair) in the pricing recursion.
    rng=np.random.default_rng(763244)
    def draw(n):return rng.integers(0,4096,(n,7),dtype=F.Z)
    count=0
    for k in range(2,17):
        for m in range(1,18-k):
            q=[draw(2) for _ in range(k)]
            r=[draw(m),draw(m)]
            for j in range(1,k-1):
                r.append(r[-2]^prod(q[j],r[-1],m))
            f=draw(k)
            out=np.bitwise_xor.reduce([mul(x,y) for x,y in zip(f,r)],axis=0)
            for i in range(1,k):
                coeff=zeros(k,m,7);coeff[:,0]=f
                for j in range(i-1):
                    coeff[j+2]^=coeff[j];coeff[j+1]^=prod(q[j+1],coeff[j],m)
                for j in range(k-1,i,-1):
                    coeff[j-2]^=coeff[j];coeff[j-1]^=prod(q[j-1],coeff[j],m)
                p,b=i-1,k-i-1
                assert not coeff[i-1,1+max(p,b-1):].any()
                assert not coeff[i,1+max(p-1,b):].any()
                val=prod(coeff[i-1],r[i-1],m)^prod(coeff[i],r[i],m)
                eq(val,out);count+=1
    return count
def main():
    count=check()
    orig=read(ROOT/'receipts/scalar.json')['VERIFIED']
    new=read(ROOT/'receipts/fused_s17.json')['VERIFIED']
    charges={k:orig['forward'][k]+orig['backward'][k] for k in orig['forward']}
    free=sum(charges[k] for k in ('control','flag_transfer','center','inverse'))
    base=orig['total_T']-free-charges['row_products']
    assert base==60960 and orig['total_T']-charges['row_products']==110756
    modes={mode:schedule(17,mode) for mode in ('plain','paired','free')}
    for m in modes.values():m.update(T_with_zero_controls_inverse_center=base+m['four_sweeps_T'],
                                       T_other_prices_retained=base+free+m['four_sweeps_T'])
    assert new['saved_T']==4*sum(16*h-22 for h in range(2,8))==1200
    ver=dict(polynomial_triples=count,random_columns_per_triple=7,original_charges=charges,
             rest_if_all_row_products_free=orig['total_T']-charges['row_products'],
             fixed_after_four_categories_removed=base,joint_saved_T=new['saved_T'])
    print('VERIFIED',ver)
    print('PROJECTED',[(k,v['per_sweep_products'],v['T_with_zero_controls_inverse_center']) for k,v in modes.items()])
    save('bounds',ver,dict(modes=modes,scope='Conditional price of a fixed family of block transfers, no claim of realizable width or gate savings outside its stated assumptions.'))
if __name__=='__main__':main()
