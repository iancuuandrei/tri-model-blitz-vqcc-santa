# SPDX-License-Identifier: Apache-2.0
"""Test alternative endpoint restore orders (q20->q21->q19->q18 etc.) and w21 / width=22 frames!"""
import time
from prefixwidth import states
from minand_struct import solve_cegar
from prefix import compact, anf

v, acc, signs = states()
B = [v >> i & 1 for i in range(7)] # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

def check_dep(name, cols, target):
    ok = compact(cols, target)
    if ok is None:
        print(f'  {name:34s}: NO')
        return None
    p = anf(cols, target, 6)
    deg = max(map(len, p), default=0) if p is not None else '>6'
    print(f'  {name:34s}: YES keys={ok[2].bit_count():3d} deg={deg}')
    return ok[2].bit_count()

print('=== REVERSE RESTORE ORDERS (q20 first, etc.) ===', flush=True)
# At start of restore(), we have: q15,q16,q17 (B[0..2]), w20..w25 (w[20..25]).
# q21 is overwritten by w25 = ~q21 ^ (q20 & w24), so q21 is available IMMEDIATELY after q20 is restored!
check_dep('q20 from w22..w25', [w[22], w[23], w[24], w[25]], B[5])
check_dep('q20 from w21..w25', [w[21], w[22], w[23], w[24], w[25]], B[5])
check_dep('q20 from q17,w21..w25', [B[2], w[21], w[22], w[23], w[24], w[25]], B[5])
check_dep('q20 from q17,w22..w25', [B[2], w[22], w[23], w[24], w[25]], B[5])
check_dep('q19 from q21,q20,w23..w25', [B[6], B[5], w[23], w[24], w[25]], B[4])
check_dep('q19 from q21,q20,w22..w25', [B[6], B[5], w[22], w[23], w[24], w[25]], B[4])
check_dep('q19 from q21,q20,w21..w25', [B[6], B[5], w[21], w[22], w[23], w[24], w[25]], B[4])
check_dep('q19 from q21,q20,q17,w22..w25', [B[6], B[5], B[2], w[22], w[23], w[24], w[25]], B[4])
check_dep('q19 from q21,q20,q17,w21..w25', [B[6], B[5], B[2], w[21], w[22], w[23], w[24], w[25]], B[4])
check_dep('q18 from q21,q20,q19,w22..w25', [B[6], B[5], B[4], w[22], w[23], w[24], w[25]], B[3])
check_dep('q18 from q21,q20,q19,w21..w25', [B[6], B[5], B[4], w[21], w[22], w[23], w[24], w[25]], B[3])
check_dep('q18 from q21,q20,q19,w20..w25', [B[6], B[5], B[4], w[20], w[21], w[22], w[23], w[24], w[25]], B[3])
check_dep('q18 from q21,q20,q19,q17,w22..w25', [B[6], B[5], B[4], B[2], w[22], w[23], w[24], w[25]], B[3])
check_dep('q18 from q21,q20,q19,q17,w21..w25', [B[6], B[5], B[4], B[2], w[21], w[22], w[23], w[24], w[25]], B[3])
check_dep('q18 from q21,q20,q19,q17,w20..w25', [B[6], B[5], B[4], B[2], w[20], w[21], w[22], w[23], w[24], w[25]], B[3])
# Also check q20 from w23,w24,w25,q19 (i.e. restoring q19 first!)
check_dep('q19 from q17,w20..w25', [B[2], w[20], w[21], w[22], w[23], w[24], w[25]], B[4])
check_dep('q20 from q19,w22..w25', [B[4], w[22], w[23], w[24], w[25]], B[5])
check_dep('q20 from q19,w21..w25', [B[4], w[21], w[22], w[23], w[24], w[25]], B[5])
check_dep('q18 from q19,q20,q21,w20..w23', [B[4], B[5], B[6], w[20], w[21], w[22], w[23]], B[3])
check_dep('q18 from q19,q20,q21,w21..w23', [B[4], B[5], B[6], w[21], w[22], w[23]], B[3])
check_dep('q18 from q19,q20,q21,w22,w23', [B[4], B[5], B[6], w[22], w[23]], B[3])
check_dep('q18 from q19,q20,q21,q17,w22,w23', [B[4], B[5], B[6], B[2], w[22], w[23]], B[3])
check_dep('q18 from q19,q20,q21,q17,w21,w22,w23', [B[4], B[5], B[6], B[2], w[21], w[22], w[23]], B[3])
check_dep('q18 from q19,q20,q21,q17,w23', [B[4], B[5], B[6], B[2], w[23]], B[3])
check_dep('q18 from q19,q20,q21,q17,w22', [B[4], B[5], B[6], B[2], w[22]], B[3])
check_dep('q18 from q19,q20,q21,q17,w21', [B[4], B[5], B[6], B[2], w[21]], B[3])
# Wait: what about q20 from q18,w22..w25?
check_dep('q20 from q18,w22..w25', [B[3], w[22], w[23], w[24], w[25]], B[5])
check_dep('q20 from q18,w23..w25', [B[3], w[23], w[24], w[25]], B[5])
# And what about q21 directly from w23, w24, w25?
check_dep('q21 from w23..w25', [w[23], w[24], w[25]], B[6])
check_dep('q21 from w24,w25', [w[24], w[25]], B[6])
check_dep('q21 from w22..w25', [w[22], w[23], w[24], w[25]], B[6])
