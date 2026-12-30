# SPDX-License-Identifier: Apache-2.0
"""Single substitution of the measured eight-word transfer. No fee for the
remaining sixteen outputs or for building the compressed intermediate."""
from base import *
from blocks import paths,tri
def first_charge(hist):
    N=sum(hist.values());assert N==102400
    charged=active=0
    starts=collections.Counter()
    for path,c in hist.items():
        m=max(i for i in path if i<=18)
        k=max(i for i in path if i<=23)
        if k==m:continue
        L=70-2*k
        starts[str((m,k))]+=c
        charged+=c*(tri(L,m)+tri(L,k))
        if m==18 and k==23 and 19 in path:active+=c
    return dict(rows=N,active=active,openings=dict(starts),products_per_direction=charged,T_both=charged*84/N)
def screen(old,replaced,measured):
    old_t=old['profile_averaged_T']
    t=old_t-replaced['T_both']+measured
    fixed=entry_budget()['left_T']+28392+4284
    assert fixed==94896
    def cap(goal):
        return entry_budget(goal=goal)['DN_exclusive_T']-fixed-old_t+replaced['T_both']
    def result(v):
        return dict(B=v,whole_B=score(889,COST+S3+fixed+t),cap_bridge_T=cap(v),excess_T=measured-cap(v))
    return dict(unmodified_T=old_t,granted_credit_T=replaced['T_both'],measured_T=measured,
        revised_T=t,whole_B=score(889,COST+S3+fixed+t),root_remaining_T=fixed,other_stages_T=COST+S3,
        target={str(k):result(k) for k in (300,290)})
def main():
    src=source()
    b=read(ROUND/'receipts'/'blocks.json')['PROJECTED']
    g=read(ROUND/'receipts'/'bridge.json')['VERIFIED']['cohorts']['weighted']
    assert b['best']['cuts']==b['full_normal_optimum']['cuts']==[23,27,30,32,34,35]
    weighted=first_charge(paths(src[:102400]))
    full=first_charge({tuple(range(36)):102400})
    assert weighted['active']==g['active'] and full['T_both']==7140
    T=g['forward_T']+g['return_T']
    a=screen(b['best'],weighted,T);z=screen(b['full_normal_optimum'],full,T)
    assert a['whole_B']>300 and z['whole_B']>a['whole_B']
    print('PROJECTED substitution',weighted,a,z)
    write('reprice',dict(scope='Exact first bulk tariff removed, for each degree profile. The blocked weight model includes unphysical free adaptive skipping elsewhere.',
        source_hash=sha(src),weighted=102400,historical=14,weighted_first=weighted,normal_first=full,
        bridge_T=T),
        dict(model='Only the new eight-word circuit is charged in full. All remaining first-block outputs, conversion, pivot routing, residual branches and access to other states are given away. Other component prices remain conditional.',
          weighted=a,normal=z,actual_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
