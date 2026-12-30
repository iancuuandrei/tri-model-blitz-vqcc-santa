# SPDX-License-Identifier: Apache-2.0
"""All 12 output coefficients of every point tested against the original errors."""
from joint_short import *
if __name__=='__main__':
    check7()
    execute('short_dense',shift.solve_gates,276327,True,'--fast' in sys.argv)
