# SPDX-License-Identifier: Apache-2.0
"""A two-root identity independent of order. Includes exhaustive finite verification."""
from pathlib import Path
import json,itertools
from degree import family,monomials,np,prod,E,L,rank,columns,pw
def main():
    t,x,g=family(35)
    assert len(t)==117 and np.all(pw(t,117)==1)
    raw=monomials(x,g)
    assert (raw[:,34]==1).all() and (raw[:,69]==t).all()
    assert not raw[:,:34].any() and not raw[:,35:69].any()
    assert rank(columns(t))==67
    roots=pw(t[:,None],np.arange(117)[None,:])
    assert rank(roots)==117
    support=sorted(set(e%117 for e in range(4095) if e.bit_count()<=2))
    assert len(support)==67
    # Field functions of binary degree <=2 are linear combinations of these characters.
    assert rank(np.concatenate([roots[:,support],columns(t)],axis=1))==len(support)
    q=0
    wanted=[0,1,3,7,8,10,45]
    live=(1<<117)-1
    proof=[]
    all_rules=[]
    for a in range(12):
        for j in range((2**a)%35,67,35):
            r=((1<<a)-j)//35
            mask=sum(1<<e for e in range(117) if (((1<<a)*(e+1)-r-1)%117) in support)
            all_rules.append((j-1,a,r,mask))
    assert len({m for m,*_ in all_rules})==len(all_rules)
    pos,other=np.triu_indices(35,1)
    h=prod(x[:,pos]^x[:,other],pw(t[:,None],116))
    assert np.all(h!=0) and h.shape==(117,595)
    for m,a,r,mask in sorted(all_rules):
        assert (1<<a)==m+1+35*r
        # The moment sum from the stored weights vs. the single power formula.
        A=prod(pw(x[:,pos],m),g[:,pos]) ^ prod(pw(x[:,other],m),g[:,other])
        B=prod(pw(h,1<<a),pw(t[:,None],(2**a-r-1)%117))
        assert np.array_equal(A,B)
        if m not in wanted:continue
        q+=int(A.size);live&=mask
        proof.append(dict(moment=m,frobenius=a,quotient=r,character_filter_hex=hex(mask),
                          surviving_after_intersection=live.bit_count()))
    assert not live and q==117*595*7
    # Finite search for shortest certificate among this orbit of moments.
    combinations=[]
    masks=[v[-1] for v in all_rules]
    for size in range(1,len(wanted)+1):
        solutions=0
        for items in itertools.combinations(masks,size):
            bits=(1<<117)-1
            for z in items:bits&=z
            solutions+=not bits
        combinations.append(solutions)
        if solutions:break
    assert len(combinations)==7 and solutions
    report=dict(VERIFIED=dict(scope="arbitrary two distinct points selected per row with their true g, for the residual-moment interface",
        inputs=len(t),pair_choices_per_input=len(pos),character_basis_rank=117,quadratic_support=support,
        identity_checks_in_certificate=q,checked_identity_total=int(h.size)*len(all_rules),orbit_moments=len(all_rules),
        certificate=proof,empty_intersections_by_size_in_this_orbit=combinations))
    (Path(__file__).resolve().parents[1]/"receipts"/"spectrum.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("VERIFIED",q,proof,combinations,flush=True)
if __name__=="__main__":main()
