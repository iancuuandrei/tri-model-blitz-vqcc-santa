# SPDX-License-Identifier: Apache-2.0
"""NORM: x (22 bits on q0..q21) -> n = x 4^k in [2^20, 2^22), k = 0..10 in binary flags F0..F3.

Own implementation of the thermometer + pruned pair-lane butterfly normaliser (mechanism: zero-supported binary
butterfly with carry selectors, Syed Asad Ali's public generator, Apache-2.0; pair-lane form as in the ThemBones/
Quantum2026 family-C patch "norm" - re-derived here, no code copied):
  1. thermometer P_j = [k >= j] = [x < 2^(22-2j)], j = 1..10: P_1 = 1 ^ x21 ^ x20 (x < 3 2^20 so x21 x20 = 0),
     P_j = P_(j-1) AND u_j, u_j = AND(~x_(23-2j), ~x_(22-2j)) erased at once.
  2. even lane (x0, x2, .., x20) and odd lane (x1, .., x21) shifted up by k with the pruned low-bit-first butterfly;
     the selector of each pair is a parity of the P_j, put on one wire by CNOTs.
  3. F = binary k as parities of the P_j, formed in place on P wires by CNOTs; the other P wires then erased.
"""
from __future__ import annotations


def selector(k, p, j):
    m = 1 << j
    return ((k >> j) & 1) ^ int((p % m) < (k % m))


def prefix_terms(truth, K):
    terms = [j for j in range(K + 1) if ((truth >> j) & 1) ^ (((truth >> (j - 1)) & 1) if j else 0)]
    for k in range(K + 1):
        assert (sum(k >= j for j in terms) & 1) == ((truth >> k) & 1)
    return terms


def lane_network(L, K, top_dead=0):
    """pairs (stage, a, b, terms) shifting a lane of L positions up by k (top k positions zero); tokens at
    positions >= L - top_dead are always zero (dead) for every k."""
    nst = max(1, K.bit_length())
    cand = []
    for j in range(nst):
        dd = 1 << j
        for p in range(L):
            q = p + dd
            if p & dd or q >= L:
                continue
            truth = sum(selector(k, p, j) << k for k in range(K + 1))
            cand.append(dict(stage=j, a=p, b=q, truth=truth, live=False))
    for k in range(K + 1):
        nl = max(0, L - k - top_dead)
        st = list(range(nl)) + [None] * (L - nl)
        for op in cand:
            if (op['truth'] >> k) & 1:
                a, b = op['a'], op['b']
                if st[a] is not None or st[b] is not None:
                    op['live'] = True
                st[a], st[b] = st[b], st[a]
    net = [op for op in cand if op['live']]
    for k in range(K + 1):
        nl = max(0, L - k - top_dead)
        st = list(range(nl)) + [None] * (L - nl)
        for op in net:
            if (op['truth'] >> k) & 1:
                st[op['a']], st[op['b']] = st[op['b']], st[op['a']]
        exp = [None] * L
        for i in range(nl):
            exp[i + k] = i
        assert st == exp, (k, st)
    for op in net:
        op['terms'] = prefix_terms(op['truth'], K)
    return net


K_MAX = 10


def _kcount(x):
    """k for an integer x (model)."""
    k = 0
    while x < (1 << 20):
        x <<= 2
        k += 1
    return k


def norm_forward(c, X):
    """X: 22 x wires (LSB first). Returns (F wires [F0..F3], P_wires_left (empty), debts) and leaves n on X."""
    P = [None] + c.alloc(K_MAX)          # P[1..10]
    # P_1 = 1 ^ x21 ^ x20
    c.x(P[1])
    c.cx(X[21], P[1])
    c.cx(X[20], P[1])
    u = c.alloc1()
    for j in range(2, K_MAX + 1):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        c.x(a)
        c.x(b)
        c.ccx(a, b, u)
        c.ccx(P[j - 1], u, P[j])
        c.and_erase(a, b, u)
        c.x(a)
        c.x(b)
    c.release([u])
    # butterfly on both lanes (odd lane: top position x21 is dead whenever it must move: x21 = 1 => k = 0)
    even = [X[2 * i] for i in range(11)]
    odd = [X[2 * i + 1] for i in range(11)]
    netE = lane_network(11, K_MAX)
    sel = c.alloc1()
    for op in netE:
        _sel_set(c, sel, op['terms'], P)
        c.cswap(sel, even[op['a']], even[op['b']])
        c.cswap(sel, odd[op['a']], odd[op['b']])
        _sel_set(c, sel, op['terms'], P)
    c.release([sel])
    # flags: F0 = P1^..^P10, F1 = P2^P4^P6^P8^P10, F2 = P4^P8, F3 = P8  (formed in place)
    F = _form_flags(c, P)
    return F


def _sel_set(c, sel, terms, P):
    for t in terms:
        if t == 0:
            c.x(sel)
        else:
            c.cx(P[t], sel)


# truth table over k = 0..10 of P_j and the flags
def _P_truth(j):
    return [int(k >= j) for k in range(K_MAX + 1)]


def _form_flags(c, P):
    """In place: wires P1..P10 -> F0 on P[1], F1 on P[2], F2 on P[4], F3 on P[8]; the other P wires are erased.
    Then the 6 leftover P_j wires (j in 3,5,6,7,9,10) are erased as functions of F (they are, since k <= 10)."""
    # F3 = P8 (already). F2 = P4 ^ P8: CX P8 -> P4. F1 = P2^P4^P6^P8^P10: on P2. F0 = parity of all: on P1.
    c.cx(P[8], P[4])                     # P4 <- P4 ^ P8 = F2
    for j in (4, 6, 10):                 # P2 <- P2 ^ (P4^P8) ^ P6 ^ P10 ^ P8? build F1 = P2^P4^P6^P8^P10
        pass
    # F1 = P2 ^ P4 ^ P6 ^ P8 ^ P10 ; current P[4] holds P4^P8
    c.cx(P[4], P[2])                     # P2 ^ P4 ^ P8
    c.cx(P[6], P[2])
    c.cx(P[10], P[2])                    # = F1
    # F0 = P1 ^ .. ^ P10 = P1 ^ P3 ^ P5 ^ P7 ^ P9 ^ (P2^P4^P6^P8^P10) = P1 ^ P3 ^ P5 ^ P7 ^ P9 ^ F1
    for j in (3, 5, 7, 9):
        c.cx(P[j], P[1])
    c.cx(P[2], P[1])                     # = F0
    F = [P[1], P[2], P[4], P[8]]
    # erase P3, P5, P6, P7, P9, P10 as functions of k (from F): each P_j = [k >= j]
    t = c.alloc1()
    c.ccx(F[0], F[1], t)                 # t = F0 F1
    left = {j: P[j] for j in (3, 5, 6, 7, 9, 10)}
    # k = F0 + 2F1 + 4F2 + 8F3, k <= 10 (F3 = 1 => F2 = 0, F1 F0 <= 2)
    # [k>=3] = F2 | F3 | (F0 F1) = F2 ^ F3 ^ t   (F2 F3 = 0; if F2|F3 then ... check) -> verified numerically below
    for j, w in left.items():
        expr = _erase_expr(j)
        _erase_by(c, w, expr, F, t)
    c.and_erase(F[0], F[1], t)
    c.release([t])
    c.release(list(left.values()))
    return F


def _erase_expr(j):
    """P_j (on k = 0..10) as  lin(1, F0..F3, t)  ^  [AND(L1, L2)], L1/L2 = XOR of a subset of {F0..F3, t} (+ const).
    Returns (lin names, None) or (lin names, ((S1, c1), (S2, c2))) with disjoint-base subsets."""
    import itertools
    base = ['F0', 'F1', 'F2', 'F3', 't']

    def val(nm, k):
        f = [(k >> i) & 1 for i in range(4)]
        return {'1': 1, 'F0': f[0], 'F1': f[1], 'F2': f[2], 'F3': f[3], 't': f[0] & f[1]}[nm]

    def lv(S, cst, k):
        v = cst
        for nm in S:
            v ^= val(nm, k)
        return v
    target = _P_truth(j)
    subsets = [S for r in range(1, 6) for S in itertools.combinations(base, r)]
    lins = [L for r in range(0, 7) for L in itertools.combinations(['1'] + base, r)]
    for L in lins:
        if all(lv([n for n in L if n != '1'], int('1' in L), k) == target[k] for k in range(K_MAX + 1)):
            return list(L), None
    best = None
    for S1 in subsets:
        for c1 in (0, 1):
            for S2 in subsets:
                if S2 <= S1:
                    continue
                for c2 in (0, 1):
                    a = [lv(S1, c1, k) & lv(S2, c2, k) for k in range(K_MAX + 1)]
                    resid = [target[k] ^ a[k] for k in range(K_MAX + 1)]
                    for L in lins:
                        if all(lv([n for n in L if n != '1'], int('1' in L), k) == resid[k] for k in range(K_MAX + 1)):
                            cost = len(S1) + len(S2) + len(L)
                            if best is None or cost < best[0]:
                                best = (cost, list(L), ((S1, c1), (S2, c2)))
                            break
    if best is None:
        raise RuntimeError(f'no erase expression for P{j}')
    return best[1], best[2]


def _form(c, wires, S, cst, avoid):
    """put XOR(S) ^ cst on one wire of S (not in avoid) by CNOTs; returns (wire, undo list)."""
    for b in S:
        if wires[b] not in avoid:
            bw = wires[b]
            break
    else:
        raise RuntimeError('no base wire')
    ops = []
    for nm in S:
        if wires[nm] != bw:
            ops.append(('cx', wires[nm], bw))
    if cst:
        ops.append(('x', bw))
    for o in ops:
        c.cx(o[1], o[2]) if o[0] == 'cx' else c.x(o[1])
    return bw, ops


def _unform(c, ops):
    for o in reversed(ops):
        c.cx(o[1], o[2]) if o[0] == 'cx' else c.x(o[1])


def _erase_by(c, w, expr, F, t):
    lin, pr = expr
    wires = {'F0': F[0], 'F1': F[1], 'F2': F[2], 'F3': F[3], 't': t}
    for nm in lin:
        if nm == '1':
            c.x(w)
        else:
            c.cx(wires[nm], w)
    if pr is None:
        return
    (S1, c1), (S2, c2) = pr
    w1, u1 = _form(c, wires, S1, c1, avoid=set())
    w2, u2 = _form(c, wires, [n for n in S2], c2, avoid={w1}) if True else None
    # S2 may contain names whose wire is w1 (already modified): recompute XOR consistently
    c.and_erase(w1, w2, w)
    _unform(c, u2)
    _unform(c, u1)


def _rebuild(c, w, expr, F, t):
    lin, pr = expr
    wires = {'F0': F[0], 'F1': F[1], 'F2': F[2], 'F3': F[3], 't': t}
    if pr is not None:
        (S1, c1), (S2, c2) = pr
        w1, u1 = _form(c, wires, S1, c1, avoid=set())
        w2, u2 = _form(c, wires, S2, c2, avoid={w1})
        c.ccx(w1, w2, w)
        _unform(c, u2)
        _unform(c, u1)
    for nm in lin:
        if nm == '1':
            c.x(w)
        else:
            c.cx(wires[nm], w)


def norm_undo(c, X, F):
    """(n on X, F) -> (x on X, F erased). Rebuild thermometer P from F, unshift, erase the chain."""
    P = [None] * (K_MAX + 1)
    P[1], P[2], P[4], P[8] = F
    others = c.alloc(6)
    for j, w in zip((3, 5, 6, 7, 9, 10), others):
        P[j] = w
    t = c.alloc1()
    c.ccx(F[0], F[1], t)
    for j in (3, 5, 6, 7, 9, 10):
        _rebuild(c, P[j], _erase_expr(j), F, t)
    c.and_erase(F[0], F[1], t)
    c.release([t])
    # invert flag formation (CNOT network) -> thermometer P1..P10
    c.cx(P[2], P[1])
    for j in (3, 5, 7, 9):
        c.cx(P[j], P[1])
    c.cx(P[10], P[2])
    c.cx(P[6], P[2])
    c.cx(P[4], P[2])
    c.cx(P[8], P[4])
    # unshift: reversed network
    even = [X[2 * i] for i in range(11)]
    odd = [X[2 * i + 1] for i in range(11)]
    netE = lane_network(11, K_MAX)
    sel = c.alloc1()
    for op in reversed(netE):
        _sel_set(c, sel, op['terms'], P)
        c.cswap(sel, odd[op['a']], odd[op['b']])
        c.cswap(sel, even[op['a']], even[op['b']])
        _sel_set(c, sel, op['terms'], P)
    c.release([sel])
    # erase the chain: P_j = P_(j-1) & u_j, top down, u_j recomputed
    u = c.alloc1()
    for j in range(K_MAX, 1, -1):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        c.x(a)
        c.x(b)
        c.ccx(a, b, u)
        c.and_erase(P[j - 1], u, P[j])
        c.and_erase(a, b, u)
        c.x(a)
        c.x(b)
    c.release([u])
    c.cx(X[20], P[1])
    c.cx(X[21], P[1])
    c.x(P[1])
    c.release([P[j] for j in range(1, K_MAX + 1)])
