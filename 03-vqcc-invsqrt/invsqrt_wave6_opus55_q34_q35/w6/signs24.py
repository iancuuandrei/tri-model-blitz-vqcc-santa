# SPDX-License-Identifier: Apache-2.0
"""Implicit-sign programs for a 24-wire MAIN head (rows 16, 15, 14 of the record-like division, m = 7).

The head keeps R mod 2^24 on 24 field wires. The control of row t (the sign of the remainder before it) is a function of
the divisor and bit 23 of that remainder ("before"), and also of the divisor and bit 23 of the remainder after the row
("after", used to erase the temporary). Patterns come from astra's admissible-range sampler (prefix.states), which
covers every legal U for each divisor, plus the exact all-x model as a check. Minimum-AND programs via the vendor
CEGAR solver. Output: analysis/signs24.json.
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra'))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra', 'vendor'))
from prefix import states
from invsqrt_fk_minand_sb import solve_cegar, evaluate

v, words, signs = states()
D = np.load(os.path.join(HERE, '..', 'analysis', 'bm_word.npz'))
xu, xv = D['u'].astype(np.int64), D['v'].astype(np.int64)
xd = 2 * (xv + 128) + 1
N = (1 << 27) + xu
def exact(t):
    """remainder before row t (= R_{t+1}) on all x, exact non-restoring prefix"""
    return (N % (xd << (t + 1))) - (xd << t)
out = {}
for t in (16, 15, 14):
    for when, j in (('before', 0), ('after', -1)):
        for r in range(1, 8):
            vb = [(v >> i) & 1 for i in range(6, 6 - r, -1)]
            inputs = vb + [(words[t + j] >> 23) & 1]
            a = np.stack(inputs + [signs[t]], axis=1)
            pats = {}
            ok = True
            for line in np.unique(a, axis=0):
                key = tuple(int(q) for q in line[:-1])
                if pats.setdefault(key, (int(line[-1]),)) != (int(line[-1]),):
                    ok = False
                    break
            if not ok:
                continue
            # exact all-x check of the same function
            Rb = exact(t) if j == 0 else exact(t - 1)
            sgn = (exact(t) < 0).astype(np.int64)
            code = np.zeros(len(xv), np.int64)
            for col in [(xv >> i) & 1 for i in range(6, 6 - r, -1)] + [(Rb >> 23) & 1, sgn]:
                code = code * 2 + col
            bad = False
            for cc in np.unique(code).tolist():
                bits = [(cc >> (r + 1 - i)) & 1 for i in range(r + 2)]
                if pats.get(tuple(bits[:-1]), (bits[-1],)) != (bits[-1],):
                    bad = True
                    break
            if bad:
                continue
            for k in range(0, 6):
                t0 = time.time()
                prog, _ = solve_cegar(pats, r + 1, 1, k, 'cadical195')
                if prog is not None:
                    break
            name = f'{t}{when}'
            prog['inputs'] = [f'v{i}' for i in range(6, 6 - r, -1)] + ['top23']
            out[name] = prog
            print(name, 'v bits', r, 'ANDs', k, 'patterns', len(pats), flush=True)
            break
        else:
            print(t, when, 'no function found')
json.dump(out, open(os.path.join(HERE, '..', 'analysis', 'signs24.json'), 'w'), indent=1)
