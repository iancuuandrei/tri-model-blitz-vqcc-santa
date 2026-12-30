# SPDX-License-Identifier: Apache-2.0
"""Zero long-lived marker slots. At the first pivot there is no previous
leading word. This short version of max_shift.last omits only that exchange."""
from joint_shift import member_shift
narrow_solver=member_shift()
_last=narrow_solver.last
def first_or_later(s,a,c,prior,j,t,up,high):
    if prior is not None:return _last(s,a,c,prior,j,t,up,high)
    assert len(c)==17 and not high
    cadd=narrow_solver.cadd
    if not up:cadd(s,j,c[1],c[0])
    for u,v in zip(c[1:],a[2:],strict=True):
        if up:cadd(s,j,u,v)
        narrow_solver.add(s,v,u)
        if not up:cadd(s,j,u,v)
    if up:cadd(s,j,c[1],c[0])
narrow_solver.HOLD=0
narrow_solver.last=first_or_later
solve_zero=narrow_solver.solve_gates

from joint_shift import *
from dual_solver17 import gate_test
from all_patterns import histories

def main():
    check7();quick='--fast' in sys.argv
    x,y,stats=inputs(quick)
    px,py,ph=histories();modes={}
    for hold in (0,):
        a=gate_test(x,y,solve_zero)
        print('HELD',hold,a['peak_Q'],a['forward_T'],a['return_T'],flush=True)
        if quick:continue
        b=gate_test(px,py,solve_zero)
        for k in ('forward_T','return_T','peak_Q','forward_ledger','return_ledger'):assert a[k]==b[k]
        ref=read(ROOT10/'receipts'/'carry17.json')['VERIFIED']
        for k in ('rows','input_sha','output_sha'):
            assert a[k]==ref['physical'][k] and b[k]==ref['synthetic'][k]
        modes[str(hold)]=dict(physical=a,synthetic=b)
    finish11('zero_core',dict(cohorts=stats,histories=ph,modes=modes,scope='Only the common solve on regular, stopped, and double cases'),
       dict(build=False,new_score=None,net_saving=None,missing=['all adjoining stages','longer degree jumps']))
if __name__=='__main__':main()
