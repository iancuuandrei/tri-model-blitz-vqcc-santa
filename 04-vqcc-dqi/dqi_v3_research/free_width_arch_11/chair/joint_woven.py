# SPDX-License-Identifier: Apache-2.0
"""Fold the first four pivot payloads without retaining four flags throughout the solve."""
from joint_narrow import *
import local_weave as woven
def check_woven(dense):
    check7()
    q=read(ROOT11/'receipts'/'local_weave.json')['VERIFIED']['physical']
    run('woven_dense' if dense else 'joint_woven',woven.solve_gates,narrow,
        max(879,q['peak_Q']),q['forward_T'],dense,'--fast' in sys.argv)
if __name__=='__main__':check_woven(False)
