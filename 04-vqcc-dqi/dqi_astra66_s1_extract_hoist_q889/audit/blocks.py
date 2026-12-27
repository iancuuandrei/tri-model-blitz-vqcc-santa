# SPDX-License-Identifier: Apache-2.0
"""Width and cost screen for explicit and relaxed extractor blocks. No installed generator changes."""
import inspect,json
from runner import W,G,Builder,ext,ce,A
from itertools import combinations
from functools import reduce
from physical import *
from tower_inverse import phase_product,kernel,rows_from_columns
from field_tensor import invert_binary_columns
def original6():
    path=G/'research/wave10/hoist6_pair.py'
    s=path.read_text()
    scope=dict(globals())
    exec(s[s.index('def hoist6('):s.index('# Reuse the independent')],scope)
    return scope['hoist6']
def count(f):
    b=Builder()
    w=[b.alloc_qubits(24) for i in range(35)]
    carry=b.alloc_qubits(24);b.x(carry[0])
    ext.b=b;ext._pa_raw=(w[33][:12],w[33][12:])
    f(ext,w[:33],carry,False)
    assert b.num_allocated_qubits==864 and b.cb==0
    return b.T,b.peak
def rank(cols):
    piv={}
    for c in cols:
        while c:
            j=c.bit_length()-1
            if j not in piv:piv[j]=c;break
            c^=piv[j]
    return len(piv)
def block(j,S=50016):
    # B0,A1,B1,A2,B2 and optionally A3. Direct recurrence and a new six-sample factorization.
    rng=np.random.default_rng(998+j)
    words=rng.integers(0,1<<24,(7,S),dtype=np.int32)
    words[:,:4]=[0,4095,4096,16777215]
    p,A,B,C,D,U,Y=words
    s3=root[U>>12] if j==7 else 0
    def coeff(t):
        val=lambda x:(x&4095)^k(t,x>>12)
        radical=lambda x,i:root[x&4095]^k(root[kap(i)]^t,root[x>>12])
        qa,qb,qc=[k(t,t)^t^kap(i) for i in range(3)]
        h=radical(D,2)^k(s3,val(D))
        m2=k(qc,root[C>>12]^s3)^k(val(C),h)
        k1=k(qc,radical(B,1))^k(qb,h)^k(val(B),m2)
        t1=k(k(qb,qc),root[A>>12])^k(qb,m2)^k(val(A),k1)
        h1=k(k(qb,qc),radical(p,0))^k(qa,k1)^k(val(p),t1)
        return t1,h1
    vals=[coeff(t) for t in range(6)]
    assert all(int(x.max())<4096 for pair in vals for x in pair)
    ranks=[]
    for a in range(j-3,17):
        z=alpha(a)
        weights=[]
        for t in range(6):
            den=1;num=1
            for u in range(6):
                if u!=t:
                    den=ce.F.mul(den,t^u)
                    num=ce._kmul(num,z^u)
            weights.append(ce._kmul(num,ce.F.invert(den)))
        H=T=0
        for w,(t,h) in zip(weights,vals):H^=k(w,h);T^=k(w,t)
        _,_,e=direct(words,z,Y,j-1)
        for i in (0,1,1,2,2):e=k(e,kap(i)^kap(a))
        assert np.all(e==(T^k(H,Y)))
        for x,y in combinations(weights,2):
            cols=[ce._kmul(w,1<<i) for w in (x,y) for i in range(12)]
            ranks.append(rank(cols))
    # Tail terms at the field point zero.
    _,_,pa=direct(words,0,Y&4095,j-1)
    for i in (0,1,1,2,2):pa=k(pa,kap(i))
    assert np.all(pa==(vals[0][0]^k(vals[0][1],Y&4095)))
    # Six separate coefficient directions are necessary for the direct linear readout.
    cols=[]
    for t in range(6):
        for i in range(12):
            col=0
            for a in range(j-3,17):
                powt=1
                for _ in range(t):powt=ce._kmul(powt,alpha(a))
                col=(col<<24)^ce._kmul(powt,1<<i)
            cols.append(col)
    return dict(block=j,samples=S,locations=20-j,degree_bound=5,readout_rank=rank(cols),two_sample_pairs=len(ranks),
                min_pair_rank=min(ranks),max_pair_rank=max(ranks),algebra_mismatches=0)
def screen():
    # Optimistic disjoint schedules. Assume free registers and no cost for moving
    # the chart entrance or resetting the third pivot, a relaxation only.
    old=2058
    payoff6=4*(186-99)+10*(166-99)+42
    payoff7=3*((186-99)+(183-99))+10*2*(166-99)+2*42
    tt,q=count(original6())
    assert tt==3*14*99+43*42 and q==888
    # Four stages evaluated independently at each sample. M degree2, K degree3,
    # T degree4, H degree5. These optimistic costs assume no reconstruction.
    screens=[]
    for j in (6,7):
        n=20-j;pay=payoff6 if j==6 else payoff7
        # Excluding location 3 from #7 removes an old product but it still needs
        # a derivative from B0 through B2. Price node 3's missing share at zero.
        maxcost=old+pay
        for groups in range(1,4):
            readouts=groups*n*99
            minbody=42*(3+4+5+6+1+2*(j==7))
            screens.append(dict(block=j,groups=groups,readout_T=readouts,unpriced_overhead_T=0,
                                budget_to_tie=maxcost,slack_after_readout=maxcost-readouts,
                                assumed_interpolation_T=minbody,optimistic_saving_in_model=maxcost-readouts-minbody))
    # Reset costs in units of K products. Forward HMR of G=1/n needs the
    # interior states V, the last (first head) product is a free phase.
    # Return reconstruction of G from C requires all k steps and a reverse
    # sweep restoring C. This counts a specific two-register schedule only.
    resets=[]
    for a in range(3,16):
        h=2*a-1
        # Relax the two sweeps to unit cost h-1 and h, with all internal states free.
        # The next node's two scale-in and two corresponding payments go away.
        # An over-credit of 2*99 is granted for erasing the first two reverse
        # queries plus 20+38 for the second-head inverse and potential extra wire.
        resets.append(dict(node=a,ordinary_steps=h,relaxed_extra_T=(2*h-1)*99,
               allowed_credit_T=6*99+58,net_excess_T=(2*h-1)*99-6*99-58))
    # Nonuniform extenders on top of the intact four-step block. A second
    # readout costs another 99 per covered node. Ignore all fixed arithmetic
    # and charge only the corresponding deleted derivative products.
    flexible=[]
    for j in (6,7):
        items=[(a,(87 if a<7 else 67)+(0 if j==6 else 84 if a<7 else 67)) for a in range(j-3,17)]
        for groups in (1,2,3):
            values=[sum(gain-groups*99 for i,(_,gain) in enumerate(items) if (s>>i)&1)
                    for s in range(1,1<<len(items))]
            best=max(values)
            arg=values.index(best)+1
            flexible.append(dict(block=j,groups=groups,nonempty_subsets=len(values),
                best_variable_credit=best,selected=[a for i,(a,_) in enumerate(items) if arg>>i&1]))
    data=dict(pair6_T=tt,peak=q,extra_blocks=flexible,pair6_vs_parent_per_direction=tt-2100-payoff6,
              pair6_vs_candidate_per_direction=tt-2058-payoff6,
              algebra=[block(6),block(7)],screens=screens,resets=resets)
    (W/'block_screen.json').write_text(json.dumps(data,indent=2))
    print(data['algebra'],tt,q)
if __name__=='__main__':screen()
