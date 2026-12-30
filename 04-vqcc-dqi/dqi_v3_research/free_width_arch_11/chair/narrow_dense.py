# SPDX-License-Identifier: Apache-2.0
"""Bitwise dense mask test on the reduced-width physical circuit."""
from joint_narrow import *
if __name__=='__main__':
    check7()
    q=read(ROOT11/'receipts'/'zero_core.json')['VERIFIED']['modes']['0']['physical']
    run('narrow_dense',solve_zero,narrow,max(879,q['peak_Q']),q['forward_T'],True,'--fast' in sys.argv)
