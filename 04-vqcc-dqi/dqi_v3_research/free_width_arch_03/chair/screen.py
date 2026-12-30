# SPDX-License-Identifier: Apache-2.0
"""Exact schedule search under explicit tariffs. No gate or net gain claim."""
from common import *
from strips import PLAN
def tail(m,b):
    small=sum(tri(2*(b-i),i)+tri(2*(b-i),i-1) for i in range(m+1,b))
    large=tri(2*(35-b),m)+tri(2*(35-b),b)
    return small,large
def row(i):return 2*i-1
def kernels(t,k):
    # Scaled adjacent row R(0)=1, update [[1+bz,c z],[z,0]] on (D,z R).
    # Charges are for two polynomials, constant coefficients extracted.
    if not k or t<2:return {}
    return {'direct':4*(k+t)-6,
            'three_shears':3*k,
            'matrix':2*(t-1)**2}
def terms(m,b,model,spare=None):
    t=b-m;s,l=tail(m,b)
    base=sum(map(row,range(m,b)));sep=base+s+l
    choices=[(sep,0,0,0,0)]
    for k in range(1,m-(2*t-1)+1):
        a=kernels(t,k)
        if not a or model=='previous':continue
        prep=a['matrix'];p=a['direct'];extra=0
        if model=='provided':prep=0
        elif model=='pay_once':pass
        elif model=='two_preps':prep*=2
        elif model=='registers':
            # 4t-2 variable coefficients, assuming no additional arithmetic scratch.
            if 4*t-2>spare:continue
        elif model=='unwrapped_shears':
            # Counterfactual. No cost for the carry or the local transformations.
            p=a['three_shears']
        elif model=='cyclic':
            if 4095%k or k<2*t:continue
            # 3 shears / point granted, and a single short product M*delta
            # mod z^t which can feed BOTH corrections via a clean copy.
            p=a['three_shears']
            extra=2*tri(t,t-1)+2*tri(t-1,t-2)
        else:raise KeyError(model)
        choices.append((sep-2*k*t+prep+p+extra,k,prep,p,extra))
    best,k,p0,p1,p2=min(choices)
    return dict(m=m,end=b,t=t,k=k,d=m-k,rows_before=base,rows_short=base-2*k*t,
         matrix=p0,postponed=p1,carry=p2,inside=s,between=l,separate=sep,total=best)
def solution(model,spare=None):
    dp={18:(0,())}
    edges={}
    for b in range(19,36):
        for m in range(18,b):edges[m,b]=terms(m,b,model,spare)
        dp[b]=min((dp[m][0]+edges[m,b]['total'],dp[m][1]+(b,)) for m in range(18,b))
    value,schedule=dp[35];prices=[edges[m,b] for m,b in zip((18,)+schedule,schedule)]
    rank=value+51;T=84*rank
    assert rank==51+sum(x['rows_short']+x['matrix']+x['postponed']+x['carry']+x['inside']+x['between'] for x in prices)
    return dict(model=model,plan=schedule,products=rank,charged_both_projection_T=T,
        projected_B_Q889=whole3(T),room_300_T=budget3()-T,room_290_T=budget3(889,290)-T,
        units=prices)
def run():
    model=['previous','provided','pay_once','two_preps','unwrapped_shears','cyclic']
    screens={k:solution(k) for k in model}
    assert screens['previous']['products']==1217
    from functools import cache
    finite=cache(lambda n:solution('registers',n))
    widths=[]
    for q in range(889,1151):
        v=finite((q-840)//12);T=v['charged_both_projection_T']
        widths.append(dict(Q=q,plan=v['plan'],T=T,B=whole3(T,q),gap300=T-budget3(q)))
    # The control matrix can be computed without such a register allocation.
    # This screen applies only to explicit materialization in clean registers.
    best=min(widths,key=lambda x:x['B'])
    test=solution('pay_once')
    print('PROJECTED',[(x,v['plan'],v['products'],v['charged_both_projection_T'],round(v['projected_B_Q889'],5)) for x,v in screens.items()],best)
    return dict(scope='Exact recurrence counts and scalar multiplication tariffs on the all-unit path only.',partitions=65536,
             cost_prior=1217,anchor=PLAN,num_widths=len(widths)),dict(
            assumptions='Fixed q=889 unless otherwise noted. Unpriced pivot extraction, reading overwritten operands, wrap except where noted, In-place demand, flags, conversion and all other exceptional paths. Symmetric multiplications are a tariff, not circuits.',
            table=screens,stored_best=best,stored_examples=[x for x in widths if x['Q'] in (889,912,936,960,1008,1056,1104,1150)],
            new_score=None,net_saving=None,build=False)
if __name__=='__main__':done3('screen',*run())
