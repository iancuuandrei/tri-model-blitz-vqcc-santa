# SPDX-License-Identifier: Apache-2.0
"""Exhaustive search for nested r=0 CSWAP+aux schedules AND r=3,2,1 Karatsuba/CSWAP schedules!"""
from itertools import combinations

D = [1 << i for i in range(7)]
ctrl_masks = {
    'l':  (0, 1, 0, 1), 'h': (0, 0, 1, 1), 'lh': (0, 1, 1, 0),
    'or': (0, 1, 1, 1), 'and': (0, 0, 0, 1), 'nlh': (0, 0, 1, 0), 'lnh': (0, 1, 0, 0),
}
lin3 = ['l', 'h', 'lh']
all7 = ['l', 'h', 'lh', 'or', 'and', 'nlh', 'lnh']

def norm(vec):
    return (vec[0], vec[1], vec[2], vec[3] & ~(1 << 6))

def pack4(v):
    return v[0] | (v[1] << 7) | (v[2] << 14) | (v[3] << 21)

def apply_cswaps(state, cswaps):
    st = [list(s) for s in state]
    for ctrl, i, j in cswaps:
        for p in range(4):
            l, h = p & 1, (p >> 1) & 1
            if (l if ctrl == 'l' else h):
                st[i][p], st[j][p] = st[j][p], st[i][p]
    return tuple(norm(s) for s in st)

_cache = {}
def mux_cost(st, tgt, ctrls_key):
    key = (st, tgt, ctrls_key)
    if key in _cache: return _cache[key]
    ctrls = lin3 if ctrls_key == 3 else all7
    t_pk = pack4(norm(tgt))
    base = [pack4(s) for s in st]
    def in_span(vecs):
        piv = {}
        for v in vecs:
            x = v
            while x:
                b = x.bit_length() - 1
                if b in piv: x ^= piv[b]
                else: piv[b] = x; break
        x = t_pk
        while x:
            b = x.bit_length() - 1
            if b in piv: x ^= piv[b]
            else: return False
        return True
    if in_span(base):
        _cache[key] = 0; return 0
    for r in range(1, 4):
        for sub in combinations(ctrls, r):
            vecs = list(base)
            for c in sub:
                cm = ctrl_masks[c]
                for s in st:
                    vecs.append(pack4((s[0] if cm[0] else 0, s[1] if cm[1] else 0, s[2] if cm[2] else 0, s[3] if cm[3] else 0)))
            if in_span(vecs):
                _cache[key] = r; return r
    _cache[key] = 99; return 99

targets = {
    0: (D[0], D[0], D[0], D[0]),
    1: (D[1], D[0], D[1], D[0]),
    2: (D[2], D[1], D[0], D[1]), # mode=1: y[7], proven 45B slack!
    3: (D[3], D[2], D[1], D[0]),
    4: (D[4], D[3], D[2], D[1]),
    5: (D[5], D[4], D[3], D[2]),
    6: (D[6], D[5], D[4], D[3]),
    7: (0,    D[6], D[5], D[4]),
    8: (0,    0,    D[6], D[5]),
}
init_st = tuple((D[i], D[i], D[i], D[i] & ~(1 << 6)) for i in range(7))

# Search nested schedules:
# Stage 0 (init_st[:6], 2 free wires): eval subset S0 (optional or_lh)
# Apply csw1 on {0..5} -> Stage 1 (st1[:6], 2 free wires): eval subset S1 (optional or_lh)
# Enter terminal(0), apply csw2 on {0..6} -> Stage 2 (st2, 1 free wire, lin3 ONLY!): eval remaining g's (incl 6,7,8)!
# Total cost = 2*(len(csw1)+len(csw2)) + sum_{g} min_cost(g) + (1 if or_lh used in Stage 0 or 1)!
# Actually: if or_lh is computed once in Stage 1 (after csw1) we only pay 1 T for Stage 1!

csw1_pool = [
    [],
    [('l',1,0)],
    [('l',1,0),('l',3,2)],
    [('l',1,0),('l',3,2),('l',5,4)],
    [('l',3,2),('l',2,1),('l',1,0)],
    [('l',5,4),('l',4,3),('l',3,2)],
    [('l',5,4),('l',4,3),('l',3,2),('l',2,1),('l',1,0)],
    [('h',2,0),('h',3,1)],
    [('h',4,2),('h',5,3)],
    [('h',4,2),('h',2,0),('h',5,3),('h',3,1)],
    [('l',1,0),('h',4,2),('h',5,3)],
    [('l',1,0),('l',3,2),('h',4,2),('h',5,3)],
]
csw2_pool = [
    [],
    [('l',6,5)],
    [('l',6,5),('l',5,4)],
    [('l',6,5),('l',5,4),('l',4,3)],
    [('l',6,5),('l',5,4),('l',4,3),('l',3,2)],
    [('l',6,5),('l',5,4),('l',4,3),('l',3,2),('l',2,1)],
    [('l',6,5),('l',5,4),('l',4,3),('l',3,2),('l',2,1),('l',1,0)],
    [('l',6,4)],
    [('l',6,4),('l',4,2)],
    [('l',6,5),('l',4,3)],
    [('l',6,5),('l',4,3),('l',2,1)],
    [('h',6,4)],
    [('h',6,4),('h',5,3)],
    [('h',6,4),('h',4,2),('h',5,3),('h',3,1)],
    [('h',6,4),('h',4,2),('h',2,0),('h',5,3),('h',3,1)],
    [('l',6,5),('h',6,4)],
    [('l',6,4),('h',6,4)],
    [('h',6,4),('l',6,5)],
    [('h',6,4),('l',5,4)],
    [('h',6,4),('l',6,5),('l',5,4)],
]

best = []
for c1 in csw1_pool:
    st1_full = apply_cswaps(init_st, c1)
    st1 = st1_full[:6]
    # costs for g=0..5 at Stage 0 (init) and Stage 1 (st1), with lin3 vs all7:
    c0_3 = [mux_cost(init_st[:6], targets[g], 3) for g in range(6)]
    c1_3 = [mux_cost(st1, targets[g], 3) for g in range(6)]
    c1_7 = [mux_cost(st1, targets[g], 7) for g in range(6)]
    for c2 in csw2_pool:
        st2 = apply_cswaps(st1_full, c2)
        c2_3 = [mux_cost(st2, targets[g], 3) for g in range(9)]
        if max(c2_3[6:]) >= 99: continue
        # Option A: no or_lh in Stage 1
        costA = 2*(len(c1)+len(c2)) + sum(min(c0_3[g], c1_3[g], c2_3[g]) for g in range(6)) + sum(c2_3[6:])
        # Option B: pay +1 for or_lh in Stage 1 (can also use all7 in Stage 1!)
        costB = 2*(len(c1)+len(c2)) + 1 + sum(min(c0_3[g], c1_7[g], c2_3[g]) for g in range(6)) + sum(c2_3[6:])
        # Option C: pay +1 for or_lh in Stage 0 (before c1)
        c0_7 = [mux_cost(init_st[:6], targets[g], 7) for g in range(6)]
        costC = 2*(len(c1)+len(c2)) + 1 + sum(min(c0_7[g], c1_3[g], c2_3[g]) for g in range(6)) + sum(c2_3[6:])
        tot = min(costA, costB, costC)
        if tot <= 20:
            tag = 'A(no_aux)' if tot == costA else ('B(aux_st1)' if tot == costB else 'C(aux_st0)')
            best.append((tot, tag, c1, c2, c2_3))

best.sort(key=lambda x: x[0])
print(f'Found {len(best)} nested r=0 schedules <= 20 T! Top 15:')
for row in best[:15]:
    tot, tag, c1, c2, c2_3 = row
    print(f'  {tot:2d} T [{tag:10s}] c1={c1}  c2={c2}  st2_g0..8={c2_3}')
