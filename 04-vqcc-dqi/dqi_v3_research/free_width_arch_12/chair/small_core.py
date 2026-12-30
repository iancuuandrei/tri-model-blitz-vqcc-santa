# SPDX-License-Identifier: Apache-2.0
"""Combine a 99-AND quadratic product with the two-half reciprocal of
free_width_arch_11/max_pair24. The 24 auxiliary bits are recycled across
both products, both families of signs, and the norm tower.
"""
from quadratic import *
import quadratic as quad
pt=member('max_pair24')
def small(s,c,den,payload,up,rev):
    old=s.hmr_targets.copy(),s.hmr_paid.copy();t=s.t_count()
    if up!=rev:enter_chart(s,payload,False)
    items=[]
    for x,div in [(den,not up),(payload,not rev)]:
        debt=mul_digit(s,c,x,div)
        items.append((x,(debt[:12],debt[12:]),not div,div))
    pt.narrow(s,c,items,False)
    if up!=rev:enter_chart(s,payload,True)
    assert old==(s.hmr_targets,s.hmr_paid)
    assert s.t_count()-t==(471 if up and rev else 555)
def solve_small(s,w,reverse):
    return quad.solve_gates(s,w,reverse,digit_service=small)

def assess(tag,solver,quick,target,limit):
    check7()
    x,y,v=fixture(quick)
    ans=gate_test(x,y,solver)
    assert ans['peak_Q']<=limit
    t=ans['forward_T']+ans['return_T']
    assert t==target,(t,target)
    if quick:return
    q=read(ROOT12/'receipts'/'quadratic.json')['VERIFIED']
    assert json.loads(json.dumps(v))==q['cohorts']
    for k in ('input_sha','output_sha'):assert ans[k]==q['physical'][k]
    diff=t-q['physical']['forward_T']-q['physical']['return_T']
    finish12(tag,dict(cohorts=v,physical=ans,extra_T_vs_quadratic=diff,
       scope='Same actual 71 words as quadratic. Fixed quadratic digit places, no access to the oracle in the circuit.'),
       dict(build=False,new_score=None,net_saving=None,full_Q=None,full_T=None,
              missing=['nonzero multiples of Q','physical raw input and global integration']))
if __name__=='__main__':assess('small_core',solve_small,'--fast' in sys.argv,109708,877)
