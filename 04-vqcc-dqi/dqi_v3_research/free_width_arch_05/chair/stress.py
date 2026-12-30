# SPDX-License-Identifier: Apache-2.0
"""Replace the third assumed join by the actual seven-row prefix."""
from local5 import *
from ledger import screen
def main():
    before=rec5('ledger')
    a=rec5('absorbing')['VERIFIED']
    prefix=rec5('seven_rows')['VERIFIED'];new=prefix['measured']
    charge=prefix['third_join_increase_T_per_direction']
    prev=a['segments']['0'];pair=a['segments']['5']
    full=new['forward_T']+new['return_T']-prefix['packet_close_T']
    old=sum(t[k] for t in (prev,pair) for k in ('inner_fwd','inner_return'))
    assert full-old==2*charge==8322
    measured=full+sum(r['inner_fwd']+r['inner_return'] for k,r in a['segments'].items() if int(k)>=7)
    assert measured==96714
    fixed=measured+6084
    first,*rest=before['PROJECTED']['missing']
    assert first['degree']==5 and len(rest)==14
    def terms(row):return row['parity_each']*2+row['post_each']
    ports=2*sum(map(terms,rest))
    access=2*sum(r['access_sensitivity_each'] for r in rest)
    assert (ports,access)==(65016,12768)
    out={}
    for tag,extra in [('with_granted_inputs',0),('with_access_proxy',access),('with_access_proxy_and_14_switches',access+14*138)]:
        out[tag]=screen(fixed+ports+extra)
    allowance={g:entry_budget(889,g)['DN_exclusive_T']-fixed for g in (300,295,290)}
    cap=before['PROJECTED']['scenarios']['conditional_access']['room']['290']
    # Preserve the same conditional price of every other term.
    threshold=terms(first)+first['access_sensitivity_each']+cap/2
    print('VERIFIED',charge,measured,ports,access)
    print('PROJECTED',out,allowance,threshold,flush=True)
    done5('stress',dict(prefix_0_to_7=full,rows_and_three_joins=measured,
          third_join_each_T=charge,first_two_source_T=old,measured_difference_both=full-old,
          scope='Only the given 7-row circuit. The price difference holds between equal lengths of regular rows, excluding temporary packet boundaries.'),
       dict(fixed_with_edges=fixed,model_14_ports=ports,access_proxy=access,
            k5_reference_each=terms(first)+first['access_sensitivity_each'],
            k5_max_each_exclusive_to_290=threshold,remaining_all=allowance,scenarios=out,
            warning='The 14 missing interfaces are not wired. No bound on unrelated algorithms, activation, skipped degrees or S3 export.',
            complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
