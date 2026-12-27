# SPDX-License-Identifier: Apache-2.0
"""Test B: Exact analysis & optimization of r=0 lane (currently 20 T) and terminal/mux in router.py."""
from itertools import combinations, product

# In r=0 lane:
# Inputs: d0, d1, d2, d3, d4, d5, J (7 wires), controls l, h (p = l + 2*h in {0, 1, 2, 3}).
# Note: when p=3 (l=1, h=1), J == 0 ALWAYS!
# Required outputs for g = 0..8:
#   g=0: d0 (0 T before any cswaps!)
#   g=1: p=0: d1, p=1: d0, p=2: d1, p=3: d0   (note: wrap for p>=2!)
#   g=2: p=0: d2, p=1: d1, p=2: d0, p=3: ANY? (in mode=1 wrap bit: d2^d1^d0 or d1 or 0 -> check!)
#   g=3: p=0: d3, p=1: d2, p=2: d1, p=3: d0
#   g=4: p=0: d4, p=1: d3, p=2: d2, p=3: d1
#   g=5: p=0: d5, p=1: d4, p=2: d3, p=3: d2
#   g=6: p=0: J,  p=1: d5, p=2: d4, p=3: d3
#   g=7: p=0: 0,  p=1: J,  p=2: d5, p=3: d4
#   g=8: p=0: 0,  p=1: 0,  p=2: J,  p=3: d5

# Let's check exact minimum Toffolis for:
# (1) l-shift on d[0..5] (5 CSWAPs) vs d[0..6] (6 CSWAPs) vs pairwise swaps (3 CSWAPs) vs h-shift (4-5 CSWAPs)!
# Actually: what if we apply a sequence of CSWAPs controlled by l or h on d[0..6] (cost 2*k T for k CSWAPs),
# and for each output g=1..8 compute the minimum number of products in (l, h, l&h) to realize target[g]?

# Represent each wire state for the 4 values of (l, h) in {(0,0),(1,0),(0,1),(1,1)} as a 4-tuple of bitmasks over {d0..d5, J}
# Remember at (1,1), J = 0!
D = [1 << i for i in range(7)] # bits 0..5 = d0..d5, bit 6 = J
def clean_p3(m): return m & ~(1 << 6) # J=0 when p=3!

targets = {
    1: (D[1], D[0], D[1], D[0]),
    2: (D[2], D[1], D[0], None), # None = don't-care (wrap bit at k=9!)
    3: (D[3], D[2], D[1], D[0]),
    4: (D[4], D[3], D[2], D[1]),
    5: (D[5], D[4], D[3], D[2]),
    6: (D[6], D[5], D[4], D[3]),
    7: (0,    D[6], D[5], D[4]),
    8: (0,    0,    D[6], D[5]),
}

def cost_output(state, tgt):
    """Find min # of (ctrl in {l, h, l^h}) products to express tgt as linear combo of state + prod(ctrl, lin_combo).
    Note: linear combo without ctrl is 0 T (or 0 T if single wire!).
    Actually, mux(ops) costs len([c for c,_ in ops if c is not None]) CCXs!
    Can express f(l,h) = A ^ l*B ^ h*C (NO l*h term!!) iff f(0,0)^f(1,0)^f(0,1)^f(1,1) == 0!
    Wait: state wires ALREADY depend on l and h!
    A single wire s_i has values (s_i0, s_i1, s_i2, s_i3).
    So an affine combo of wires (0 T) is ANY XOR of state wires!
    Adding 1 product (ctrl, lin_combo) adds (0, X, 0, X) for ctrl=l, (0, 0, X, X) for ctrl=h, (0, X, X, 0) for ctrl=l^h!
    Wait: with 2 products (l, X) and (h, Y), we can fix ANY f with f0^f1^f2^f3 = 0? No, wait: X and Y are linear combos of state wires (which may depend on l, h!).
    Let's solve exact min-products (0, 1, 2, or 3 using lh) by checking small subsets!
    """
    # Represent a 4-tuple of 7-bit masks (with bit 6 cleared at index 3) as a 28-bit int!
    def pack4(t):
        return (t[0]) | (t[1] << 7) | (t[2] << 14) | (clean_p3(t[3]) << 21)
    # Wait: if tgt[3] is None, mask out bits 21..27!
    care = (1 << 21) - 1 if tgt[3] is None else (1 << 28) - 1
    goal = pack4((tgt[0], tgt[1], tgt[2], tgt[3] or 0)) & care
    wires = [pack4(s) & care for s in state]
    # Linear span helper
    def in_span(basis, vec):
        b = {}
        for x in basis:
            while x:
                k = x.bit_length() - 1
                if k not in b: b[k] = x; break
                x ^= b[k]
        x = vec
        while x:
            k = x.bit_length() - 1
            if k not in b: return False
            x ^= b[k]
        return True
    # 0 products: goal in span(wires)
    if in_span(wires, goal): return 0
    # Multiply wire vector by ctrl mask:
    # l: (0,1,0,1), h: (0,0,1,1), l^h: (0,1,1,0), lh: (0,0,0,1)
    def mul(w, c):
        out = 0
        for i in range(4):
            if (c >> i) & 1:
                out |= w & (127 << (7 * i))
        return out & care
    C_L = 0b1010; C_H = 0b1100; C_LH_XOR = 0b0110; C_AND = 0b1000
    wL = [mul(w, C_L) for w in wires]
    wH = [mul(w, C_H) for w in wires]
    wX = [mul(w, C_LH_XOR) for w in wires]
    wA = [mul(w, C_AND) for w in wires]
    # 1 product: goal in span(wires + wC) for C in (L, H, X)
    for wC in (wL, wH, wX):
        if in_span(wires + wC, goal): return 1
    # 2 products: pair of (L, H), (L, X), (H, X)
    for w1, w2 in ((wL, wH), (wL, wX), (wH, wX)):
        if in_span(wires + w1 + w2, goal): return 2
    # 3 products (needs lh!):
    if in_span(wires + wL + wH + wA, goal): return 3
    return 99

def eval_swaps(name, swaps, pre_done=()):
    """swaps: list of (ctrl_name, i, j) applied to d[0..6]."""
    st = [(D[i], D[i], D[i], clean_p3(D[i])) for i in range(7)]
    # Evaluate any outputs done BEFORE swaps
    tot = 0
    details = {}
    for g in pre_done:
        c = cost_output(st, targets[g])
        details[g] = c; tot += c
    for ctl, i, j in swaps:
        a, b = st[i], st[j]
        na, nb = list(a), list(b)
        for p in range(4):
            l, h = p & 1, (p >> 1) & 1
            on = l if ctl == 'l' else h if ctl == 'h' else (l ^ h)
            if on: na[p], nb[p] = b[p], a[p]
        st[i], st[j] = tuple(na), tuple(nb)
    tot += 2 * len(swaps)
    for g in range(1, 9):
        if g in pre_done: continue
        c = cost_output(st, targets[g])
        details[g] = c; tot += c
    print(f'{name:36s}: swaps={len(swaps)} (2*{len(swaps)}={2*len(swaps):2d}T) + mux={tot-2*len(swaps):2d}T = {tot:2d}T  {details}')

# 1. #44 baseline: 6 l-cswaps
eval_swaps('#44 6 l-cswaps (all)', [('l', i, i-1) for i in range(6, 0, -1)])
# 2. 5 l-cswaps on d[0..5] (no J in cswaps!)
eval_swaps('5 l-cswaps on d[0..5]', [('l', i, i-1) for i in range(5, 0, -1)])
# 3. 4 l-cswaps on d[1..5]
eval_swaps('4 l-cswaps on d[1..5]', [('l', i, i-1) for i in range(5, 1, -1)], pre_done=(1,))
# 4. 3 pairwise l-cswaps (0,1),(2,3),(4,5)
eval_swaps('3 pair l-cswaps (0,1)(2,3)(4,5)', [('l',0,1),('l',2,3),('l',4,5)])
# 5. 3 pairwise l-cswaps + (4,6)
eval_swaps('3 pair + (4,6) l-cswaps', [('l',0,1),('l',2,3),('l',4,5),('l',4,6)])
# 6. 4 h-cswaps (shift d[0..5] by 2h)
eval_swaps('4 h-cswaps on d[0..5]', [('h',4,2),('h',2,0),('h',5,3),('h',3,1)], pre_done=(1,))
# 7. 5 h-cswaps (shift d[0..6] by 2h)
eval_swaps('5 h-cswaps on d[0..6]', [('h',6,4),('h',4,2),('h',2,0),('h',5,3),('h',3,1)], pre_done=(1,))
# 8. 3 h-cswaps (2,0)(4,2)(5,3)
eval_swaps('3 h-cswaps', [('h',4,2),('h',2,0),('h',5,3)], pre_done=(1,))
# 9. 0 cswaps (pure mux with lh!)
eval_swaps('0 cswaps (needs lh=+1T)', [])
# 10. 2 h-cswaps (4,2)(5,3) + 3 pair l-cswaps
eval_swaps('3 l-pair + 2 h-cswaps', [('l',0,1),('l',2,3),('l',4,5),('h',4,2),('h',5,3)])
# 11. 5 l-cswaps on d[1..6] (skip i=1!)
eval_swaps('5 l-cswaps on d[1..6]', [('l', i, i-1) for i in range(6, 1, -1)], pre_done=(1,))
# 12. 4 l-cswaps on d[2..6]
eval_swaps('4 l-cswaps on d[2..6]', [('l', i, i-1) for i in range(6, 2, -1)], pre_done=(1,))
# 13. Mix: l-cswap (6,5), (5,4), (4,3) + h-cswap?
eval_swaps('3 l-cswaps (6,5)(5,4)(4,3)', [('l',6,5),('l',5,4),('l',4,3)], pre_done=(1,))
