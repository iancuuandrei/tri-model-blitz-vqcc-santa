# SPDX-License-Identifier: Apache-2.0
"""Budget reconciliation. All prices are for the existing best tree
retaining all charges except the two specifically replaced transfers."""
from local4 import *
def price(products=0,inverses=0,inv_T=0,extra_T=0):
    # This simply charges twice the supplied single-direction counts, and
    # does not purport to furnish the erasure or circuit.
    fee=2*(42*products+inv_T*inverses)+extra_T
    return dict(products=products,inverses=inverses,T_per_inverse=inv_T,
      target_cost_T=fee,remaining_300_T=room4()-fee,whole_B=project4(fee))
def main():
    old=rec3('retree')['PROJECTED']['forced_unit_screen_889']['2']['separate_H_D']
    terms=[i for i in old['tree'] if i[1]-i[0]==3]
    assert terms==[[18,21,22,420,47],[28,31,32,504,59]]
    fixed=old['T']-2*sum(cost+access for _,_,_,cost,access in terms)
    assert fixed==85962 and room4()==budget3()-fixed
    assert 58*84<room4()<59*84
    direct=rec3('direct3')['PROJECTED']['cost']
    assert [direct[str(m)]['products'] for m in (18,28)]==[43,47]
    assert [direct[str(m)]['reciprocals'] for m in (18,28)]==[3,4]
    fees=[0,66,78,102,114]
    counts=[dict(inv_T=p,number_inverses=n,
            max_products=math.ceil((room4()-2*n*p)/84)-1)
            for p in fees for n in range(8)]
    print('PROJECTED',price(90,7),price(58),price(58,7,66),price(0))
    done4('pricing',dict(fixed_T=fixed,sites=terms,prior_M=90,prior_I=7,prior_score=cert['score_B'] if 'score_B' in cert else None),
       dict(prior=price(90,7),threshold_300_T=room4(),threshold_290_T=room4(889,290),
            limits=counts,scope='Conditional rates. Inversions are priced by sensitivity, not at a claimed universal minimum.',build=False,net_saving=None))
if __name__=='__main__':main()
