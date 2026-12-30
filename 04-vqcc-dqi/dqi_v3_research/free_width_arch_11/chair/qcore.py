# SPDX-License-Identifier: Apache-2.0
"""Width/schedule probe on the exact shared solver. Only the number of retained
zero predicates changes. The test compares every step with roll-forward receipts.
"""
from joint_shift import *
from dual_solver17 import gate_test
from all_patterns import histories

def main():
    check7();quick='--fast' in sys.argv
    x,y,stats=inputs(quick)
    px,py,ph=histories();modes={}
    for hold in (range(1,11) if quick else (1,)):
        shift.HOLD=hold
        a=gate_test(x,y,shift.solve_gates)
        print('HELD',hold,a['peak_Q'],a['forward_T'],a['return_T'],flush=True)
        if quick:continue
        b=gate_test(px,py,shift.solve_gates)
        for k in ('forward_T','return_T','peak_Q','forward_ledger','return_ledger'):assert a[k]==b[k]
        ref=read(ROOT10/'receipts'/'carry17.json')['VERIFIED']
        for k in ('rows','input_sha','output_sha'):
            assert a[k]==ref['physical'][k] and b[k]==ref['synthetic'][k]
        modes[str(hold)]=dict(physical=a,synthetic=b)
    finish11('qcore',dict(cohorts=stats,histories=ph,modes=modes,scope='Only the common solve on regular, stopped, and double cases'),
       dict(build=False,new_score=None,net_saving=None,missing=['all adjoining stages','longer degree jumps']))
if __name__=='__main__':main()
