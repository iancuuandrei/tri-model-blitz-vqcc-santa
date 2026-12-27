# SPDX-License-Identifier: Apache-2.0
"""Exhaustively optimize r=0 (and r=3,2,1) in router.py under exact 2-free-wire constraint."""
import numpy as np

# In r=0:
# BEFORE `with terminal(0) as J:` we have 2 free wires (can hold 1 auxiliary control like l|h or l&h or ~l&h,
# OR a Karatsuba share, while mux uses the 2nd free wire!).
# INSIDE `with terminal(0) as J:` we have 1 free wire (so mux can ONLY use existing wires l, h, l^h as controls,
# and each cswap costs 2 T fwd+rev!).
#
# WAIT A SECOND!!
# What if we compute `J` FIRST, do `g=6, 7, 8` INSIDE `with terminal(0)`, THEN close `terminal(0)` (2 free wires!),
# and THEN do `g=0..5`?!
# Let's check the cost of BOTH parts independently!
#
# PART 1: `g=0..5` (NO J needed, 2 free wires available!):
# Remember with 3 pairwise l-cswaps (d1<->d0, d3<->d2, d5<->d4) = 6 T:
#   g=0: 0 T (before cswap)
#   g=1: 0 T (e1)
#   g=3: 1 T (e3 ^ h*(e3^e1))
#   g=5: 1 T (e5 ^ h*(e5^e3))
#   with or_lh = l|h (1 T, and_lh = l^h^or_lh FREE!):
#     g=2 (mode=1, p=3->d1): e2 ^ or_lh*(e2^e0) -> 1 T!
#     g=4: e4 ^ or_lh*(e4^e2) ^ and_lh*(e2^e0) -> 2 T!
#   TOTAL for g=0..5 = 6 + 0 + 0 + 1 + 1 + 1 + 1 + 2 = 12 T!
#   Wait: can we do g=0..5 in <= 11 T?!
#   Check WITHOUT 3 l-cswaps, using Karatsuba + 2 free wires (or 2 cswaps, or h-cswaps)!
#
# PART 2: `g=6, 7, 8` (needs J, ONLY 1 free wire available inside `with terminal(0)`!):
#   Look at g=6, 7, 8 as functions of (l, h) in {00, 10, 01, 11}, knowing J=0 at (1,1):
#     g=6: (00: J,  10: d5, 01: d4, 11: d3)
#     g=7: (00: 0,  10: J,  01: d5, 11: d4)
#     g=8: (00: 0,  10: 0,  01: J,  11: d5)
#   WAIT A SECOND!!
#   Look at what happens if we do `cswap(l, J, d5), cswap(l, d5, d4), cswap(l, d4, d3)` (ONLY 3 l-cswaps = 6 T!)
#   INSIDE `with terminal(0)`!!
#   After `cswap(l, J, d5); cswap(l, d5, d4); cswap(l, d4, d3)` (3 T fwd + 3 T rev = 6 T):
#     l=0: (d3, d4, d5, J)
#     l=1: (J,  d3, d4, d5)  [wait: d'[6]=d5, d'[5]=d4, d'[4]=d3, d'[3]=J]
#   CHECK g=6, 7, 8 on (d'[3], d'[4], d'[5], d'[6])!!
#     g=6: l=0,h=0: J =d'[6]; l=1,h=0: d5=d'[6]; l=0,h=1: d4=d'[4]; l=1,h=1: d3=d'[4] -> d'[6] ^ h*(d'[6]^d'[4]) = 1 T!!
#     g=7: l=0,h=0: 0; l=1,h=0: J=d'[3]; l=0,h=1: d5=d'[5]; l=1,h=1: d4=d'[5] -> l*d'[3] ^ h*d'[5] (at l=1,h=1: d'[3]=J=0!!) = 2 T!!
#     g=8: l=0,h=0: 0; l=1,h=0: 0; l=0,h=1: J=d'[6]; l=1,h=1: d5=d'[6] -> h*d'[6] = 1 T!!
#   OH!! MY!! GOD!!
#   WAIT A SECOND!! STOP EVERYTHING!!
#   COUNT PART 2 WITH ONLY 3 l-CSWAPS: 6 + 1 + 2 + 1 = 10 T!! (Wait: can we SHARE those 3 l-cswaps with PART 1?!)
#   YES!! Look at PART 1 + PART 2 when we do `cswap(l, J, d5), (d5, d4), (d4, d3)` AND THEN `cswap(l, d3, d2)`...
#   WAIT: let's write a small exact search over ALL CSWAP prefix/suffix schedules for r=0!

def eval_schedule(cswaps_before, cswaps_inside, use_or_lh_before=True, g2_alt='d1'):
    """Compute exact Toffoli cost of an r=0 schedule.
    State has 7 slots: 0..5 = d0..d5, 6 = J (only valid inside terminal!).
    Each cswap is (ctrl, i, j) where ctrl in ('l', 'h').
    """
    # Represent each slot's value for each p in (0,1,2,3) as a bitmask over {d0..d5, J} (7 bits: 0..5=d0..d5, 6=J).
    # Note at p=3, J=0 so bit 6 is masked off!
    def apply_cswaps(state, cswaps):
        st = [list(s) for s in state]
        for ctrl, i, j in cswaps:
            for p in range(4):
                l, h = p & 1, (p >> 1) & 1
                if (l if ctrl == 'l' else h):
                    st[i][p], st[j][p] = st[j][p], st[i][p]
        return st

    # Targets for g=0..8 (each is a 4-tuple of bitmasks for p=0,1,2,3):
    D = [1 << i for i in range(7)]
    g2_p3 = {'0': 0, 'd1': D[1], 'd0': D[0]}[g2_alt]
    targets = {
        0: [D[0], D[0], D[0], D[0]],
        1: [D[1], D[0], D[1], D[0]],
        2: [D[2], D[1], D[0], g2_p3],
        3: [D[3], D[2], D[1], D[0]],
        4: [D[4], D[3], D[2], D[1]],
        5: [D[5], D[4], D[3], D[2]],
        6: [D[6], D[5], D[4], D[3]],
        7: [0,    D[6], D[5], D[4]],
        8: [0,    0,    D[6], D[5]],
    }
    # Mask out J at p=3 for all comparisons:
    def norm(vec):
        return [vec[0], vec[1], vec[2], vec[3] & ~(1 << 6)]

    def mux_cost(st, tgt, avail_ctrls):
        """Min #Toffolis for a single mux implementing tgt using wires in st and controls in avail_ctrls.
        A mux is linear_base ^ sum_{c in subset} c * linear_c, where each non-zero linear_c costs 1 T!
        Wait: if tgt == single wire in st (no ctrl), cost = 0 T!
        If tgt == XOR of wires (no ctrl), cost = 0 T (only if phase on XOR via CNOTs)!
        Actually check exact minimal number of controls needed from avail_ctrls!
        """
        t = norm(tgt)
        # Check if t is a linear combination of st[i] (constant in p, i.e., 0 T!):
        # Wait: every wire w has 4-tuple of 7-bit masks (28 bits).
        # Controls: each ctrl c has a 4-bit mask over p in {0,1,2,3}.
        # Available basis vectors for (None) are st[i]; for ctrl c are [st[i][p] if c(p) else 0].
        # Since we can choose ANY subset of wires for each ctrl, a ctrl c contributes ANY vector in span(st) masked by c(p)!
        # Let's check for each subset of controls of size 0, 1, 2, 3 if t lies in sum of spans!
        ctrl_masks = {
            'l':  (0, 1, 0, 1),
            'h':  (0, 0, 1, 1),
            'lh': (0, 1, 1, 0), # l ^ h
            'or': (0, 1, 1, 1), # l | h
            'and':(0, 0, 0, 1), # l & h
            'nlh':(0, 0, 1, 0), # ~l & h
            'lnh':(0, 1, 0, 0), # l & ~h
        }
        def pack4(v):
            return v[0] | (v[1] << 7) | (v[2] << 14) | (v[3] << 21)
        t_pk = pack4(t)
        base_vecs = [pack4(norm(s)) for s in st]
        def in_span(vecs, target):
            piv = {}
            for v in vecs:
                x = v
                while x:
                    b = x.bit_length() - 1
                    if b in piv: x ^= piv[b]
                    else: piv[b] = x; break
            x = target
            while x:
                b = x.bit_length() - 1
                if b in piv: x ^= piv[b]
                else: return False
            return True
        if in_span(base_vecs, t_pk):
            return 0, ()
        from itertools import combinations
        for r in range(1, min(4, len(avail_ctrls) + 1)):
            for sub in combinations(avail_ctrls, r):
                vecs = list(base_vecs)
                for c in sub:
                    cm = ctrl_masks[c]
                    for s in st:
                        ns = norm([s[p] if cm[p] else 0 for p in range(4)])
                        vecs.append(pack4(ns))
                if in_span(vecs, t_pk):
                    return r, sub
        return 99, None

    init_st = [[D[i]] * 4 for i in range(7)]
    # Check several clean structures!
    return targets, apply_cswaps, mux_cost, init_st

targets, apply_cswaps, mux_cost, init_st = eval_schedule([], [])

# Test 1: How cheap is g=0..5 with various cswap sets + optional 1 aux control (or_lh, which also gives and_lh=l^h^or_lh, ~l&h=or_lh^l, l&~h=or_lh^h FREE!!)?
# WAIT A SECOND!! READ THAT COMMENT AGAIN!!
# ONCE YOU COMPUTE `or_lh = l | h` (1 T `and_compute` / 0 T `and_erase`):
#   ALL 7 NONZERO BOOLEAN FUNCTIONS OF (l, h) ARE *LINEAR* IN (l, h, or_lh)!!
#   - l
#   - h
#   - l ^ h
#   - or_lh = l | h
#   - l ^ h ^ or_lh = l & h
#   - or_lh ^ l = ~l & h
#   - or_lh ^ h = l & ~h
# EVERY SINGLE ONE OF THEM IS FREE AS A SINGLE MUX CONTROL!!
all7 = ['l', 'h', 'lh', 'or', 'and', 'nlh', 'lnh']
lin3 = ['l', 'h', 'lh']

print('=== PART A: g=0..5 BEFORE terminal (2 free wires -> can compute or_lh for 1 T!) ===')
configs_05 = [
    ('no cswaps', []),
    ('1 l-cswap (1,0)', [('l',1,0)]),
    ('2 l-cswaps (1,0),(3,2)', [('l',1,0),('l',3,2)]),
    ('3 l-cswaps (1,0),(3,2),(5,4)', [('l',1,0),('l',3,2),('l',5,4)]),
    ('3 l-cswaps chain (5,4),(4,3),(3,2)', [('l',5,4),('l',4,3),('l',3,2)]),
    ('4 l-cswaps (5,4),(4,3),(3,2),(2,1)', [('l',5,4),('l',4,3),('l',3,2),('l',2,1)]),
    ('5 l-cswaps (5,4)..(1,0)', [('l',5,4),('l',4,3),('l',3,2),('l',2,1),('l',1,0)]),
    ('2 h-cswaps (2,0),(3,1)', [('h',2,0),('h',3,1)]),
    ('3 h-cswaps (4,2),(2,0),(3,1)', [('h',4,2),('h',2,0),('h',3,1)]),
    ('4 h-cswaps (4,2),(2,0),(5,3),(3,1)', [('h',4,2),('h',2,0),('h',5,3),('h',3,1)]),
    ('2 h-cswaps (4,2),(5,3)', [('h',4,2),('h',5,3)]),
    ('1 l + 2 h: (1,0),(4,2),(5,3)', [('l',1,0),('h',4,2),('h',5,3)]),
    ('2 l + 2 h: (1,0),(3,2),(4,2),(5,3)', [('l',1,0),('l',3,2),('h',4,2),('h',5,3)]),
]
for nm, csw in configs_05:
    st = apply_cswaps(init_st, csw)[:6] # only d0..d5!
    # Also g=0..5 can be evaluated BEFORE cswap if cheaper (e.g. g=0 is always 0 T, g=1 is 1 T before cswap):
    for g2_alt in ('d1', '0'):
        _, _, mc, _ = eval_schedule([], [], g2_alt=g2_alt)
        tgts, _, _, _ = eval_schedule([], [], g2_alt=g2_alt)
        # Cost with lin3 (0 aux) vs all7 (+1 aux)
        c_lin = 2 * len(csw) + sum(min(mc(init_st[:6], tgts[g], lin3)[0], mc(st, tgts[g], lin3)[0]) for g in range(6))
        c_all = 2 * len(csw) + 1 + sum(min(mc(init_st[:6], tgts[g], all7)[0], mc(st, tgts[g], all7)[0]) for g in range(6))
        if g2_alt == 'd1' or c_all <= 11 or c_lin <= 11:
            print(f'  {nm:36s} g2={g2_alt:2s}: lin3={c_lin:2d} T, with_or_lh={c_all:2d} T')

print('\n=== PART B: FULL g=0..8 WITH cswaps INSIDE terminal (NO aux -> lin3 only!) ===')
configs_full = [
    ('#44: 6 l-cswaps chain (6,5)..(1,0)', [('l',6,5),('l',5,4),('l',4,3),('l',3,2),('l',2,1),('l',1,0)]),
    ('5 l-cswaps (6,5),(5,4),(4,3),(3,2),(2,1)', [('l',6,5),('l',5,4),('l',4,3),('l',3,2),('l',2,1)]),
    ('5 l-cswaps (6,5),(5,4),(4,3),(3,2),(1,0)', [('l',6,5),('l',5,4),('l',4,3),('l',3,2),('l',1,0)]),
    ('4 l-cswaps (6,5),(5,4),(4,3),(3,2)', [('l',6,5),('l',5,4),('l',4,3),('l',3,2)]),
    ('3 l-cswaps (6,5),(5,4),(4,3)', [('l',6,5),('l',5,4),('l',4,3)]),
    ('5 h-cswaps (6,4),(4,2),(2,0),(5,3),(3,1)', [('h',6,4),('h',4,2),('h',2,0),('h',5,3),('h',3,1)]),
    ('4 h-cswaps (6,4),(4,2),(5,3),(3,1)', [('h',6,4),('h',4,2),('h',5,3),('h',3,1)]),
    ('3 h-cswaps (6,4),(4,2),(5,3)', [('h',6,4),('h',4,2),('h',5,3)]),
    ('4 l-pairs (6,5),(4,3),(2,1)', [('l',6,5),('l',4,3),('l',2,1)]),
    ('3 l-pairs (1,0),(3,2),(5,4) + (6,4)', [('l',1,0),('l',3,2),('l',5,4),('l',6,4)]),
    ('3 l-pairs (1,0),(3,2),(5,4) + (6,5)', [('l',1,0),('l',3,2),('l',5,4),('l',6,5)]),
]
for nm, csw in configs_full:
    st = apply_cswaps(init_st, csw)
    for g2_alt in ('d1', '0'):
        tgts, _, mc, _ = eval_schedule([], [], g2_alt=g2_alt)
        # g=0..5 can be done BEFORE terminal with or_lh (cost +1 if any uses non-lin3!), OR inside terminal with st & lin3!
        per_g_in = [mc(st, tgts[g], lin3)[0] for g in range(9)]
        tot_in = 2 * len(csw) + sum(per_g_in)
        # Hybrid: do subset of g=0..5 BEFORE terminal with init_st & all7 (+1 if any uses all7), rest inside with st & lin3
        per_g_pre = [mc(init_st[:6], tgts[g], all7)[0] for g in range(6)]
        best_hyb = 2 * len(csw) + 1 + sum(min(per_g_in[g], per_g_pre[g]) for g in range(6)) + sum(per_g_in[6:])
        if g2_alt == 'd1':
            print(f'  {nm:42s} g2={g2_alt}: all_in={tot_in:2d} {per_g_in}, hyb={best_hyb:2d}')

print('\n=== PART C: SPLIT! Do g=0..5 BEFORE terminal (best of A), and g=6..8 INSIDE terminal (with own cswaps)! ===')
configs_68 = [
    ('0 cswaps', []),
    ('1 l-cswap (6,5)', [('l',6,5)]),
    ('2 l-cswaps (6,5),(5,4)', [('l',6,5),('l',5,4)]),
    ('3 l-cswaps (6,5),(5,4),(4,3)', [('l',6,5),('l',5,4),('l',4,3)]),
    ('1 h-cswap (6,4)', [('h',6,4)]),
    ('2 h-cswaps (6,4),(5,3)', [('h',6,4),('h',5,3)]),
    ('1 l + 1 h: (6,5),(5,3)', [('l',6,5),('h',5,3)]),
    ('1 l + 1 h: (6,5),(6,4)', [('l',6,5),('h',6,4)]),
    ('1 h + 1 l: (6,4),(6,5)', [('h',6,4),('l',6,5)]),
    ('1 h + 1 l: (6,4),(5,4)', [('h',6,4),('l',5,4)]),
    ('1 h + 1 l: (5,3),(6,5)', [('h',5,3),('l',6,5)]),
]
for nm, csw in configs_68:
    st = apply_cswaps(init_st, csw)
    costs = [mux_cost(st, targets[g], lin3)[0] for g in (6, 7, 8)]
    print(f'  g=6,7,8 {nm:26s}: {2*len(csw) + sum(costs):2d} T (csw={2*len(csw)}, g6..8={costs})')
