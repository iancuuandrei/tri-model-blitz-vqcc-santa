# SPDX-License-Identifier: Apache-2.0
"""Check endpoint digit/restore dependencies & min-AND counts + w21 recovery."""
import time
from prefixwidth import states
from minand_struct import solve_cegar
from prefix import compact, anf

v, acc, signs = states()
B = [v >> i & 1 for i in range(7)] # B[0]=q15 .. B[6]=q21
# w[k] = 1 - signs[k - 9]? Let's match verify_logic.py:
# verify_logic: for t in range(18, 10, -1): w{t+9} = (acc >= 0) = 1 - signs[t]
# So w25=1-s[16], w24=1-s[15], w23=1-s[14], w22=1-s[13], w21=1-s[12], w20=1-s[11]
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

print('=== CHECK REVERSE RESTORE ORDERS FOR q18, q19, q20 ===')
# Available at restore(): w20..w25 (and w19? wait: states() only goes down to t=11 -> w20)
# Also B[0]=q15, B[1]=q16, B[2]=q17, B[6]=q21 (wait: B[6] holds w25 until restored by M[0]^=(M[1]&w24)!)
# Wait: M[1] is q20 (B[5])!
for qname, qi in [('q18', 3), ('q19', 4), ('q20', 5)]:
    for label, cols in [
        ('w20..w25', [w[20], w[21], w[22], w[23], w[24], w[25]]),
        ('q17,w20..w25', [B[2], w[20], w[21], w[22], w[23], w[24], w[25]]),
        ('q17,w21..w25', [B[2], w[21], w[22], w[23], w[24], w[25]]),
        ('q17,w22..w25', [B[2], w[22], w[23], w[24], w[25]]),
        ('q16,q17,w20..w25', [B[1], B[2], w[20], w[21], w[22], w[23], w[24], w[25]]),
        ('q18,w21..w25', [B[3], w[21], w[22], w[23], w[24], w[25]]),
        ('q18,w22..w25', [B[3], w[22], w[23], w[24], w[25]]),
        ('q18,q19,w23..w25', [B[3], B[4], w[23], w[24], w[25]]),
    ]:
        ok = compact(cols, B[qi])
        if ok is not None:
            p = anf(cols, B[qi], 5)
            deg = max(map(len, p), default=0) if p is not None else '>5'
            print(f'  {qname} from {label:18s}: YES! keys={ok[2].bit_count():3d} deg={deg}')
        else:
            print(f'  {qname} from {label:18s}: NO')

# Also test SAT for q19 (k=3?), w23 (k=3?), q18 (k=5?), w23_t13 (k=5), w23_t12 (k=5)
def try_sat(name, cols, target, k):
    pats = {}
    for idx in range(len(target)):
        key = tuple(int(c[idx]) for c in cols)
        pats[key] = (int(target[idx]),)
    t0 = time.time()
    prog, used = solve_cegar(pats, len(cols), 1, k, 'cadical195')
    print(f'SAT {name:16s} n={len(cols)} keys={len(pats):3d} k={k}: {"SAT" if prog else "UNSAT"} ({time.time()-t0:.2f}s)', flush=True)
    if prog: print('  ', prog, flush=True)

# Check w23_t13 at k=5, w23_t12 at k=5, w21_from_w20 at k=6,7
Brev = B[::-1]
try_sat('w23_t13', Brev[:5] + [(acc[13]>>22)&1], signs[14]^signs[13], 5)
try_sat('w23_t12', Brev[:6] + [(acc[12]>>22)&1], signs[13], 5)
try_sat('q19_no_w22', [B[3], w[21], w[23], w[24], w[25]] if compact([B[3], w[21], w[23], w[24], w[25]], B[4]) else [B[3], w[21], w[22], w[23], w[24], w[25]], B[4], 3)
try_sat('w23_k3', Brev[:5] + [w[22]], w[23], 3)
