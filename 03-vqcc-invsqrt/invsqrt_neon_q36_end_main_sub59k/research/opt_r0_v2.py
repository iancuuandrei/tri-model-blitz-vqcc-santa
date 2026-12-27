# SPDX-License-Identifier: Apache-2.0
"""Verify r=0 optimizations (3 l-cswaps + or_lh + g=2,4,6,8) and check LP margin for p=3 wrap variants!"""
import numpy as np
from numeric import frontend, main, reference
from folded import correction
from exception import adjust, offset
from router import observable
from scipy.optimize import linprog
import math

# 1. Check exact truth tables of r=0 for g=0..8 under 3 l-cswaps:
# e0 = (d0, d1), e1 = (d1, d0)  [l=0, l=1]
# e2 = (d2, d3), e3 = (d3, d2)
# e4 = (d4, d5), e5 = (d5, d4)
# Note J == 0 when (l,h) == (1,1) (k=9)!
# Let's test if we can synthesize ALL of g=2,4,6,8 AND g=7 with minimal Toffolis using 1 or 2 clean wires!

# Verify algebraic formulas for g=0..8 on symbolic bits d0..d5, J (with J=0 when l=1,h=1):
for alt_g2 in ['0', 'd1', 'd0', 'd5']:
    ok = True
    for l in (0, 1):
        for h in (0, 1):
            p = l + 2 * h
            # random bit values for d0..d5, J (J=0 if p==3)
            for trial in range(16):
                d = [(trial >> i) & 1 for i in range(6)]
                J = 0 if p == 3 else ((trial >> 6) & 1)
                e0, e1 = (d[0], d[1]) if l == 0 else (d[1], d[0])
                e2, e3 = (d[2], d[3]) if l == 0 else (d[3], d[2])
                e4, e5 = (d[4], d[5]) if l == 0 else (d[5], d[4])
                or_lh = l | h
                and_lh = l & h
                # Expected g=0..8:
                exp = {
                    0: d[0],
                    1: d[1] if p in (0, 2) else d[0],
                    2: [d[2], d[1], d[0], 0 if alt_g2 == '0' else (d[1] if alt_g2 == 'd1' else (d[0] if alt_g2 == 'd0' else d[5]))][p],
                    3: [d[3], d[2], d[1], d[0]][p],
                    4: [d[4], d[3], d[2], d[1]][p],
                    5: [d[5], d[4], d[3], d[2]][p],
                    6: [J,    d[5], d[4], d[3]][p],
                    7: [0,    J,    d[5], d[4]][p],
                    8: [0,    0,    J,    d[5]][p],
                }
                got = {
                    0: d[0],
                    1: e1,
                    2: e2 ^ (or_lh & (e2 ^ e0)) if alt_g2 == 'd1' else exp[2],
                    3: e3 ^ (h & (e3 ^ e1)),
                    4: e4 ^ (or_lh & (e4 ^ e2)) ^ (and_lh & (e2 ^ e0)),
                    5: e5 ^ (h & (e5 ^ e3)),
                    6: J ^ (or_lh & (J ^ e4)) ^ (and_lh & (e4 ^ e2)),
                    7: (l & J) ^ (h & e5),
                    8: (h & J) ^ (and_lh & e4),
                }
                for g in range(9):
                    if exp[g] != got[g]:
                        ok = False
    print(f'alt_g2={alt_g2:2s}: symbolic formulas exact = {ok}')

# WAIT A SECOND! Look at g=6 and g=8 with ONLY 1 free wire inside `with terminal(r) as J:`!
# Inside `with terminal(r) as J:`, we have J (on wire z) and 1 free wire t!
#Wait: what if we compute `or_lh = l | h` BEFORE `with terminal(r) as J:`? Then inside `with terminal`, we have 0 free wires -> can't allocate J!
# Wait: what if we do cswap(l, J, e4) inside `with terminal(r) as J:`?
# Wait: AFTER cswap(l, J, e4) (2 T):
#   J' = (J if l=0 else d5)
#   e4' = (d4 if l=0 else J) [note e4' = 0 if l=1,h=1!]
# Check g=6, 7, 8 on (J', e4', e5, e2):
#   g=8: h & J'  -> (0, 0, J, d5) -> 1 T!!
#   g=7: l*J ^ h*e5 -> Wait: when l=1, e4'=J=0 if h=1, and e4'=J if h=0! So l*e4' = l*J!!
#        Check l*e4' ^ h*e5:
#        l=0,h=0: 0
#        l=1,h=0: e4' = J
#        l=0,h=1: e5 = d5
#        l=1,h=1: e4' ^ e5 = J ^ d4 = 0 ^ d4 = d4!! -> 2 T!!
#   g=6: (p=0: J=J', p=1: d5=J', p=2: d4=e4', p=3: d3=e2)
#        Wait: h=0 -> J'; h=1,l=0 -> e4'; h=1,l=1 -> e2!
#        Check J' ^ h*(J' ^ e4') ^ (l&h)*(e4' ^ e2) = still needs l&h!
#        WAIT A SECOND!! What if we ALSO do `cswap(l, e4', e2)`? No, that's 2 T (total 2+2+1+2+1 = 8 T vs 6 T)!
#        WAIT: what if we DO `and_lh = l & h` inside `with terminal`? We only have 1 free wire!
#        WAIT A SECOND!! FOR g=6, g=7, g=8 WITHOUT `cswap(l, J, e4)`:
#        Suppose we DO `cswap(h, J, e4)` (2 T)!!
#        After `cswap(h, J, e4)`:
#          J'' = (J if h=0 else e4 = (d4 if l=0 else d5))
#          e4'' = (e4 if h=0 else J) -> note at l=1,h=1, J=0 so e4''=0!
#        Wait: let's test ALL possible 1-cswap and 2-cswap transforms on (d0..d5, J) for g=6,7,8!!

# 2. Check LP margin for alt_g2 = 'd1' (p=3, g=2 -> y[(4 + (0-9)&3)] = y[7]) AND check if ANY other wrap bit improves LP margin!
from angles import WITNESS, features, fit
base = fit()
print(f"\nBaseline #44 LP margin = {base['margin']}, charge = {base['charge']:.6f}")

# Test alt_g2 in ('d1', 'd0', 'd5', 'd1^d0') on WITNESS + full domain check!
x_all = np.arange(1, 3133453, dtype=np.int64)
# Fast check on WITNESS first, then full check on 250k + worst!
x_w = np.array(WITNESS, dtype=np.int64)
k_w, q_w, p_w = adjust(x_w, *frontend(x_w))
y_w, _ = main(q_w, 2 * p_w + correction()[(p_w >> 7) + 2048])
# Check how many WITNESS points even have k==9!
print(f"WITNESS points with k==9: {int(np.sum(k_w == 9))} (x={x_w[k_w==9].tolist()})")

# Check ALL x with k==9 (only x=4..15!! 12 inputs!!):
x9 = np.arange(4, 16, dtype=np.int64)
k9, q9, p9 = adjust(x9, *frontend(x9))
y9, _ = main(q9, 2 * p9 + correction()[(p9 >> 7) + 2048])
t9, tol9 = reference(x9)
for name, alt_bits in [
    ('0 (#44)', np.zeros_like(y9)),
    ('d1 (y[7], mode=1)', (y9 >> 7) & 1),
    ('d0 (y[3])', (y9 >> 3) & 1),
    ('d5 (y[23])', (y9 >> 23) & 1),
]:
    w9 = observable(y9, k9)
    # replace bit 8 (g=2, r=0) with alt_bits:
    w9 = (w9 & ~(1 << 8)) | (alt_bits.astype(np.int64) << 8)
    A9 = (w9[:, None] >> np.arange(33)) & 1
    e9 = ((w9.astype(np.uint64) << 28) + (offset(x9).astype(np.uint64) << 61) - t9).view(np.int64)
    slack9 = tol9 - np.abs(e9 + A9 @ np.array(base['delta'], dtype=np.int64))
    print(f"  k=9 alt_g2={name:18s}: min slack (with #44 delta!) = {int(slack9.min()):>12d} (vs base margin {base['margin']})")
