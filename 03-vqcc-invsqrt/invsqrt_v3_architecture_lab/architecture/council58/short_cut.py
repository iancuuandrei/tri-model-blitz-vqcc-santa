# SPDX-License-Identifier: Apache-2.0
"""A care-set rank witness for the missing m=6 cleanup. An obstruction
on any subset also holds on the full domain. No statement about changing
coordinates or about sharing intermediate wires with a preceding block.
"""
from short_front import *
from centre_bound import bits,rank,combinations

def run():
    c,p,rw=build_front()
    # Deterministic stress set with all exceptional inputs and evenly
    # distributed ordinary rows. Use actual wires at the forward boundary.
    x=np.unique(np.r_[np.arange(1,1025),np.arange(1025,N+1,389)]).astype(np.int64)
    s=core.K.Sim(len(x),35)
    s.set_word(range(22),x);s.run(c.ops)
    k=s.get_word(range(22,26));code=s.get_word(p,True);v=s.get_word(range(16,22))
    assert np.array_equal(code,front(0)['p'][x-1])
    t,q,c3=formula(0)
    f=((q+np.minimum(c3,60)+1)&~1)+(t&1)
    u=2*code+f[(code>>6)+8192]
    targets=[bits(s.q[w])for w in rw]+[bits(k>>3)]
    result=[]
    for name,val,width in [('P',code,20),('U',u,21)]:
        lookup=[bits((z>>i)&1)for z,n in [(np.minimum(k,7),3),(v,6),(val,width)]for i in range(n)]
        all_terms=[(1<<len(x))-1]+lookup;records=[]
        for d in [1,2]:
            if d==2:all_terms.extend(a&b for a,b in combinations(lookup,2))
            r=rank(all_terms);delta=rank(all_terms+targets)-r
            records.append(dict(degree=d,rank=r,independent_excess=delta))
        result.append(dict(word=name,records=records))
    out=dict(legal_rows=len(x),sample='1..1024 then 1025..3133452 step 389',
        garbage=rw+[25],retained='word, v, min(k,7)',tests=result)
    print(out,flush=True);save('m6_0/cut.json',out)
if __name__=='__main__':run()
