# SPDX-License-Identifier: Apache-2.0
"""Fast check of reverse restore orders & SAT min-AND counts for endpoint undigits."""
import time, numpy as np
from pathlib import Path
from minand_struct import solve_cegar
from prefix import compact, anf

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [v >> i & 1 for i in range(7)] # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

def chk(name, cols, tgt):
    ok = compact(cols, tgt)
    if ok is None:
        print(f'  {name:38s}: NO')
        return None
    p = anf(cols, tgt, 6)
    deg = max(map(len, p), default=0) if p is not None else '>6'
    print(f'  {name:38s}: YES keys={ok[2].bit_count():3d} deg={deg}')
    return cols

# Check q19 with q21, q20, q17 + w20..w24 (after q20, q21 restored!)
chk('q19 from q21,q20,q17,w20..w24', [B[6], B[5], B[2], w[20], w[21], w[22], w[23], w[24]], B[4])
chk('q19 from q21,q20,q17,w20..w23', [B[6], B[5], B[2], w[20], w[21], w[22], w[23]], B[4])
chk('q19 from q21,q20,q17,w20..w22', [B[6], B[5], B[2], w[20], w[21], w[22]], B[4])
chk('q19 from q21,q20,w20..w24',     [B[6], B[5], w[20], w[21], w[22], w[23], w[24]], B[4])
chk('q19 from q21,q20,w20..w23',     [B[6], B[5], w[20], w[21], w[22], w[23]], B[4])

# Check q18 with q21, q20, q19, q17 + w20..w24
chk('q18 from q21,q20,q19,q17,w20..w24', [B[6], B[5], B[4], B[2], w[20], w[21], w[22], w[23], w[24]], B[3])
chk('q18 from q21,q20,q19,q17,w20..w23', [B[6], B[5], B[4], B[2], w[20], w[21], w[22], w[23]], B[3])
chk('q18 from q21,q20,q19,q17,w20..w22', [B[6], B[5], B[4], B[2], w[20], w[21], w[22]], B[3])
chk('q18 from q21,q20,q19,q17,w20,w21',  [B[6], B[5], B[4], B[2], w[20], w[21]], B[3])
chk('q18 from q21,q20,q19,q17,w20',      [B[6], B[5], B[4], B[2], w[20]], B[3])
chk('q18 from q21,q20,q19,w20..w24',     [B[6], B[5], B[4], w[20], w[21], w[22], w[23], w[24]], B[3])
chk('q18 from q21,q20,q19,w20..w22',     [B[6], B[5], B[4], w[20], w[21], w[22]], B[3])
chk('q18 from q21,q20,q19,w20,w21',      [B[6], B[5], B[4], w[20], w[21]], B[3])
chk('q18 from q21,q20,q19,w20',          [B[6], B[5], B[4], w[20]], B[3])

# Also check q20 from q19,w22..w25, q19 from q17,w20..w25, etc.
# Run SAT on promising small ones!
def sat_min(name, cols, tgt, ks):
    pats = {}
    for i in range(len(tgt)):
        pats[tuple(int(c[i]) for c in cols)] = (int(tgt[i]),)
    for k in ks:
        t0 = time.time()
        prog, used = solve_cegar(pats, len(cols), 1, k, 'cadical195')
        print(f'SAT {name:30s} n={len(cols)} keys={len(pats):3d} k={k}: {"SAT" if prog else "UNSAT"} ({time.time()-t0:.2f}s)', flush=True)
        if prog:
            print('  ', prog, flush=True)
            return k, prog
    return None, None

print('\n=== SAT MIN-AND TESTS ===', flush=True)
# q20 from q17, w21..w25 (58 keys)
sat_min('q20(q17,w21..25)', [B[2], w[21], w[22], w[23], w[24], w[25]], B[5], [3, 4])
# q20 from q19, w22..w25 (23 keys)
sat_min('q20(q19,w22..25)', [B[4], w[22], w[23], w[24], w[25]], B[5], [2, 3])
# q18 from q21,q20,q19,q17,w20,w21 (if valid!)
for nm, cols in [
    ('q18(q21,q20,q19,w20,w21)', [B[6], B[5], B[4], w[20], w[21]]),
    ('q18(q21,q20,q19,q17,w20,w21)', [B[6], B[5], B[4], B[2], w[20], w[21]]),
    ('q18(q21,q20,q19,q17,w20..22)', [B[6], B[5], B[4], B[2], w[20], w[21], w[22]]),
    ('q19(q21,q20,w20..23)', [B[6], B[5], w[20], w[21], w[22], w[23]]),
    ('q19(q21,q20,q17,w20..23)', [B[6], B[5], B[2], w[20], w[21], w[22], w[23]]),
    ('q19(q17,w20..25)', [B[2], w[20], w[21], w[22], w[23], w[24], w[25]]),
]:
    if compact(cols, B[3] if nm.startswith('q18') else B[4]) is not None:
        sat_min(nm, cols, B[3] if nm.startswith('q18') else B[4], [2, 3, 4, 5])
