# SPDX-License-Identifier: Apache-2.0
"""Retariff the delayed strips after applying the two measured point laws.
All supply and coordinate changes not specified are free hypotheses."""
from common import *
from screen import tail
def correct(t):
    # At t>=2 the readout family streams R_i from adj W and multiplies
    # immediately into two outputs, with a single HMR for each component.
    x=sum(2*i-1+2*(i+1) for i in range(1,t))
    y=sum(2*i+2*(i+1)-int(i==t-1) for i in range(t))
    assert x+y==4*t*t-t-2
    return 42*(x+y)+12*t
def solve_basis(price,prep,physical=False):
    dp={18:(51*42,())}
    for b in range(19,36):
        options=[]
        for m in range(18,b):
            t=b-m;before,suffix=tail(m,b)
            high=sum(2*i-1 for i in range(m,b))
            for k in [0]+[k for k in range(2*t,m-2*t+2) if 4095%k==0 and t>=2]:
                if k and physical and (k,t)!=(9,4):continue
                removed=2*k*t
                point=price*k;wrap=correct(t) if k else 0
                control=84*(t-1)**2 if k and prep else 0
                fee=42*(high+before+suffix-removed)+point+wrap+control
                prev,steps=dp[m]
                options.append((prev+fee,steps+((m,b,k,point,wrap,control),)))
        dp[b]=min(options)
    a,seq=dp[35]
    return dict(per_point_T=price,prep=prep,schedule=seq,T_both=2*a,B=whole3(2*a),
        margin_300_T=budget3()-2*a)
def main():
    phys=rec3('physical')['VERIFIED']['cohorts']['weighted']
    alt=rec3('point')['VERIFIED']['cohorts']['weighted']
    assert correct(4)==phys['components']['correction']==2484 and phys['components']['points']==9*168
    assert alt['T_each_point_each_direction']==138
    cases={str(a)+('_prepared' if prep else '_given'):solve_basis(a,prep) for a in (126,138,168) for prep in (False,True)}
    assert cases['138_given']['T_both']==95844 and cases['168_given']['T_both']==99888
    assert all(v['margin_300_T']<0 for v in cases.values())
    print('PROJECTED after corrections',[(k,v['T_both'],round(v['B'],5)) for k,v in cases.items()])
    done3('reprice',dict(scope='Only the anchor is measured. Other k,t terms come from the generalized operation counts.',
          anchor_t4_wrap_T_each=correct(4),anchor_k9_points_T_each=9*168,anchor_alternative_points_T_each=9*138),
        dict(model='Reoptimized normal two-factor partitions after including the explicit adjugate carry network. Costs omit access control, D to N and nonordinary paths. Even 126 T is included as a free-pivot thought experiment.',
            cases=cases,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
