# SPDX-License-Identifier: Apache-2.0
"""Independent, per-digit count and exact optimization of one family of links.
All parameters are public. An omitted or retained link changes only two sums.
This is not a bound for unrestricted synthesis.
"""
def audit(src,fused):
    # The longest 35-term principal inverse is recomputed below in isolation
    # using the R17 cost plan, and compared to every observed T counter.
    from source30 import rt
    N=35
    principal=[int(rt.pricing(N-i)[0]) for i in range(N)]
    plain=[354+v+(2*(99*(34-i)+273) if i<34 else 0) for i,v in enumerate(principal)]
    assert plain==src['forward']['by_digit']==src['backward']['by_digit']
    f=plain.copy();b=plain.copy()
    links=[];gain=0
    for i in range(1,32):
        m=32-i
        open_cost=2*99+84+273+50*int(i>=3)
        twice=2*354
        direct=84*(m-1)
        # Replacing a pure multiply group by a pure divide group removes
        # two 42-T scaled coefficients but scales the two halves of each target.
        best=2*(99*m-open_cost)-min(twice,direct)
        use=best>0
        if use:
            assert direct>twice
            f[i-1]-=99*m;b[i-1]-=99*m
            f[i]+=open_cost;b[i]+=open_cost+twice;gain+=best
        links.append(dict(index=i,tail=m,net_if_selected=best,selected=use))
    assert f==fused['forward']['by_digit'] and b==fused['backward']['by_digit']
    assert [r['index'] for r in links if r['selected']]==list(range(1,23))
    assert sum(r['tail'] for r in links if r['selected'])==451
    assert gain==47302==fused['saved_T']
    base=dict(unit_inverse=2*sum(principal),head=2*35*354,scales=4*595*99,
              shared_norm=4*34*273,grammar=2*9047)
    assert sum(base.values())==src['total_T']
    combined=dict(base)
    combined['scales']-=2*451*99
    combined['roll_and_restore']=2*(22*(2*99+84+273)+20*50)+22*708
    assert sum(combined.values())==fused['total_T']
    return dict(plain=base,fused=combined,links=links,net_T=gain,
                segments_with_three_materialized_digits=2**31,
                without_principal_if_free=fused['total_T']-combined['unit_inverse'],
                one_E_per_later_digit_per_direction=2*595*99)
if __name__=='__main__':
    from source30 import load,TRIAL
    def verify(tag):return load(TRIAL/'receipts'/(tag+'.json'))['VERIFIED']
    q=audit(verify('source30'),verify('fusion30'))
    print('VERIFIED counts',q['plain'],q['fused'],q['net_T'])
