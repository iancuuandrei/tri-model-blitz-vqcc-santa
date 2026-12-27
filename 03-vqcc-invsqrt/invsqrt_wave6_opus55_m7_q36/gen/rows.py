# SPDX-License-Identifier: Apache-2.0
"""Ripple adders on explicit wires (own code).

Literals: None (constant 0), 1 (constant 1), or (wire, neg) with neg in {0,1}.
add_clean : T += A + cin (mod 2^n), every carry held on a scratch wire, erased top-down for free (Gidney):
            one Toffoli per non-trivial carry, no phase debt.
add_debt  : the same sum in one low-to-high pass, carries on two alternating scratch wires, each carry measured
            once the next exists: one Toffoli per carry, returns the debts {i: bit} ((-1)^(bit * c_i) owed).
add_undo  : T -> T - A - cin given the forward debts (the subtraction recomputes exactly the forward carries:
            ~(~T + A + cin) has carry c_i equal to the forward add's), repays them and erases its own carries
            within the given number of scratch wires (pebbling with recomputation).
All three need the carries c_i = maj(t_{i-1}, a_{i-1}, c_{i-1}); c_0 = cin; the carry out of the top is dropped.
"""
from __future__ import annotations


def lit_w(w, neg=0):
    return (w, neg)


def is_wire(l):
    return isinstance(l, tuple)


def neg(l):
    if l is None:
        return 1
    if l == 1:
        return None
    return (l[0], 1 - l[1])


def _xor_into(c, l, w):
    """w ^= value(l)"""
    if l is None:
        return
    if l == 1:
        c.x(w)
        return
    c.cx(l[0], w)
    if l[1]:
        c.x(w)


def _apply_neg(c, l):
    if is_wire(l) and l[1]:
        c.x(l[0])


def _fix_lit(l):
    """literal value to a plain wire after _apply_neg (neg folded)."""
    return l


def maj_into(c, t, a, ci, w):
    """w ^= maj(t, a, ci); t is a wire literal (target bit, current value t), w a zero wire. Returns #Toffoli."""
    lits = [t, a, ci]
    consts = [l for l in lits if not is_wire(l)]
    wires = [l for l in lits if is_wire(l)]
    if len(consts) >= 2:
        # maj with two constants: (0,0)->0, (1,1)->1, (0,1)-> the wire
        s = sum(1 if l == 1 else 0 for l in consts)
        if s == 0:
            return 0
        if s == 2:
            c.x(w)
            return 0
        if wires:
            _xor_into(c, wires[0], w)
        return 0
    if len(consts) == 1:
        k = consts[0]
        p, q = wires
        if k is None:      # AND
            _and_lits(c, p, q, w)
        else:              # OR = ~(~p & ~q)
            _and_lits(c, neg(p), neg(q), w)
            c.x(w)
        return 1
    # three wires: CX c a; CX c b; CCX a b w; CX c b; CX c a; CX c w   (c = ci, a = a, b = t)
    cw, aw, tw = ci, a, t
    # normalise negations: maj(~x, ~y, ~z) = ~maj(x,y,z); fold individually via X conjugation
    for l in (cw, aw, tw):
        _apply_neg(c, l)
    C, A, Tt = cw[0], aw[0], tw[0]
    c.cx(C, A)
    c.cx(C, Tt)
    c.ccx(A, Tt, w)
    c.cx(C, Tt)
    c.cx(C, A)
    c.cx(C, w)
    for l in (cw, aw, tw):
        _apply_neg(c, l)
    return 1


def _and_lits(c, p, q, w):
    _apply_neg(c, p)
    _apply_neg(c, q)
    c.ccx(p[0], q[0], w)
    _apply_neg(c, p)
    _apply_neg(c, q)


def maj_is_trivial(t, a, ci):
    consts = [l for l in (t, a, ci) if not is_wire(l)]
    return len(consts) >= 2


def phase_quad(c, m, terms):
    """apply (-1)^(m * f), f = XOR of terms; a term is a tuple of literals (product of 1 or 2 literals) or 1.
    Literals with neg are expanded: (x^1)y = xy ^ y."""
    # expand to monomials over plain wires
    mon = {}

    def add_mon(key):
        mon[key] = mon.get(key, 0) ^ 1
    for tm in terms:
        if tm == 1:
            add_mon(())
            continue
        lits = list(tm)
        # each literal: const or (w, n) = w ^ n
        parts = [[]]   # list of monomials (tuples of wires) in the product
        coef = [1]
        polys = []
        for l in lits:
            if l is None:
                polys = None
                break
            if l == 1:
                polys.append([()])
            else:
                if l[1]:
                    polys.append([(l[0],), ()])
                else:
                    polys.append([(l[0],)])
        if polys is None:
            continue
        acc = [()]
        for poly in polys:
            new = []
            for m1 in acc:
                for m2 in poly:
                    new.append(tuple(sorted(set(m1) ^ set(m2)) if False else _mul(m1, m2)))
            acc = new
        for mm in acc:
            add_mon(mm)
    for key, v in mon.items():
        if not v:
            continue
        if key == ():
            c.neg(c=m)
        elif len(key) == 1:
            c.z(key[0], c=m)
        elif len(key) == 2:
            c.cz(key[0], key[1], c=m)
        else:
            raise ValueError('cubic phase')


def _mul(m1, m2):
    s = set(m1)
    for w in m2:
        if w in s:
            pass   # x*x = x
        s.add(w)
    return tuple(sorted(s))


def maj_phase(c, m, tcur, t_is_sum, a, ci):
    """(-1)^(m * maj(t0, a, ci)) where the target wire tcur holds t0 (t_is_sum False) or s = t0^a^ci."""
    if not t_is_sum:
        terms = [(tcur, a), (tcur, ci), (a, ci)]
    else:
        # maj = s a ^ s c ^ a ^ c ^ a c
        terms = [(tcur, a), (tcur, ci), (a,), (ci,), (a, ci)]
    phase_quad(c, m, terms)


def sum_update(c, t, a, ci):
    """t ^= a ^ ci (t a wire literal; its neg is a relabelling, so plain XOR into its wire)."""
    _xor_into(c, a, t[0])
    _xor_into(c, ci, t[0])


# --------------------------------------------------------------------------------------------------- adders
def add_clean(c, T, A, cin=None, repay=None):
    """T (list of wires, LSB first) += A (list of literals, len n) + cin, mod 2^n. Needs scratch for the
    non-trivial carries c_1..c_{n-1}. repay: {i: bit} -> 'Z carry_i if bit' while c_i is held (or for a trivial
    carry, the phase applied to its literal)."""
    n = len(T)
    repay = dict(repay or {})
    carries = [cin]            # literal of c_i
    held = []                  # scratch wires to free
    tl = [(w, 0) for w in T]
    for i in range(n - 1):
        t, a, ci = tl[i], A[i], carries[i]
        if maj_is_trivial(t, a, ci):
            consts = [l for l in (t, a, ci) if not is_wire(l)]
            s = sum(1 if l == 1 else 0 for l in consts)
            wires = [l for l in (t, a, ci) if is_wire(l)]
            nxt = None if s == 0 else (1 if s == 2 else wires[0])
            carries.append(nxt)      # a virtual carry; a target-bit literal stays valid until its sum update
            continue
        w = c.alloc1()
        maj_into(c, t, a, ci, w)
        held.append((i + 1, w, 'maj'))
        carries.append((w, 0))
    for i, b in repay.items():
        _repay(c, carries[i], b)
    # top position: sum only
    sum_update(c, tl[n - 1], A[n - 1], carries[n - 1])
    # down: for i = n-2..0: sum at i, then erase carry c_{i+1} (needs t_i (now sum), a_i, c_i)
    hmap = {i: (w, kind) for (i, w, kind) in held}
    for i in range(n - 2, -1, -1):
        sum_update(c, tl[i], A[i], carries[i])
        if i + 1 in hmap:
            w, kind = hmap[i + 1]
            if kind == 'maj':
                m = c.hmr(w)
                maj_phase(c, m, tl[i], True, A[i], carries[i])
            else:
                # copy of the original target bit: t0 = s ^ a ^ c
                src = kind[1]
                m = c.hmr(w)
                phase_quad(c, m, [(tl[i],), (A[i],), (carries[i],)] if True else [])
            c.release([w])
    return 0


def _repay(c, l, b):
    if l is None:
        return
    if l == 1:
        c.neg(c=b)
        return
    c.z(l[0], c=b)
    if l[1]:
        c.neg(c=b)


def add_debt(c, T, A, cin=None):
    """one pass low to high; carries measured once the next exists. Returns debts {i: bit} for carries held on
    scratch wires (trivial carries owe nothing)."""
    n = len(T)
    tl = [(w, 0) for w in T]
    debts = {}
    cur = cin               # literal of c_i
    cur_w = None            # scratch wire of c_i if any (i index)
    cur_i = 0
    for i in range(n - 1):
        t, a = tl[i], A[i]
        if maj_is_trivial(t, a, cur):
            consts = [l for l in (t, a, cur) if not is_wire(l)]
            s = sum(1 if l == 1 else 0 for l in consts)
            wires = [l for l in (t, a, cur) if is_wire(l)]
            if s == 0:
                nxt, nw = None, None
            elif s == 2:
                nxt, nw = 1, None
            else:
                nxt = wires[0]
                nw = None
                if nxt[0] == t[0]:
                    # carry = original target bit; after the sum update t = ~t0 ^ ... ; recompute as literal
                    # t_new = t0 ^ a ^ cur with a, cur constants => t0 = t_new ^ a ^ cur
                    kk = (1 if a == 1 else 0) ^ (1 if cur == 1 else 0)
                    sum_update(c, t, a, cur)
                    nxt = (t[0], t[1] ^ kk)
                    if cur_w is not None:
                        debts[cur_i] = c.hmr(cur_w)
                        c.release([cur_w])
                    cur, cur_w, cur_i = nxt, None, i + 1
                    continue
            sum_update(c, t, a, cur)
            if cur_w is not None:
                debts[cur_i] = c.hmr(cur_w)
                c.release([cur_w])
            cur, cur_w, cur_i = nxt, nw, i + 1
            continue
        w = c.alloc1()
        maj_into(c, t, a, cur, w)
        sum_update(c, t, a, cur)
        if cur_w is not None:
            debts[cur_i] = c.hmr(cur_w)
            c.release([cur_w])
        cur, cur_w, cur_i = (w, 0), w, i + 1
    sum_update(c, tl[n - 1], A[n - 1], cur)
    if cur_w is not None:
        debts[cur_i] = c.hmr(cur_w)
        c.release([cur_w])
    return debts


def complement(c, T):
    for w in T:
        c.x(w)


def add_undo(c, T, A, cin=None, debts=None, scratch=None):
    """T holds T0 + A + cin (mod 2^n); restore T0 = ~(~T + A + cin), repaying `debts` (carry index -> bit).
    With enough scratch this is add_clean on the complemented target (n-1 Toffolis)."""
    complement(c, T)
    add_clean(c, T, A, cin, repay=debts)
    complement(c, T)


# --------------------------------------------------------------------------------------------------- rows
def _carries_plan(T, A, cin):
    """symbolic carry plan for positions 0..n-2 (carry c_{i+1}); returns list kind per i: 'triv' or 'maj'."""
    n = len(T)
    kinds = []
    cur = cin
    for i in range(n - 1):
        t = (T[i], 0)
        if maj_is_trivial(t, A[i], cur):
            consts = [l for l in (t, A[i], cur) if not is_wire(l)]
            s = sum(1 if l == 1 else 0 for l in consts)
            wires = [l for l in (t, A[i], cur) if is_wire(l)]
            cur = None if s == 0 else (1 if s == 2 else wires[0])
            kinds.append('triv')
        else:
            kinds.append('maj')
            cur = (-1, 0)
    return kinds


def row_add_debt(c, T, A, cin=None):
    """add_debt with the carry into the top position written straight into the top target (no scratch, no debt).
    Requires A[n-1] is None. Returns debts {i: bit}."""
    n = len(T)
    assert A[n - 1] is None
    tl = [(w, 0) for w in T]
    debts = {}
    cur, cur_w, cur_i = cin, None, 0
    for i in range(n - 1):
        t, a = tl[i], A[i]
        last = (i == n - 2)
        if maj_is_trivial(t, a, cur):
            consts = [l for l in (t, a, cur) if not is_wire(l)]
            s = sum(1 if l == 1 else 0 for l in consts)
            wires = [l for l in (t, a, cur) if is_wire(l)]
            nxt = None if s == 0 else (1 if s == 2 else wires[0])
            if last:
                # top: T[n-1] ^= c_{n-1}; nxt may be the original t_i
                if is_wire(nxt) and nxt[0] == t[0]:
                    _xor_into(c, nxt, tl[n - 1][0])
                    sum_update(c, t, a, cur)
                else:
                    sum_update(c, t, a, cur)
                    _xor_into(c, nxt, tl[n - 1][0])
                if cur_w is not None:
                    debts[cur_i] = c.hmr(cur_w)
                    c.release([cur_w])
                return debts
            if is_wire(nxt) and nxt[0] == t[0]:
                kk = (1 if a == 1 else 0) ^ (1 if cur == 1 else 0)
                sum_update(c, t, a, cur)
                nxt = (t[0], t[1] ^ kk)
            else:
                sum_update(c, t, a, cur)
            if cur_w is not None:
                debts[cur_i] = c.hmr(cur_w)
                c.release([cur_w])
            cur, cur_w, cur_i = nxt, None, i + 1
            continue
        if last:
            maj_into(c, t, a, cur, tl[n - 1][0])
            sum_update(c, t, a, cur)
            if cur_w is not None:
                debts[cur_i] = c.hmr(cur_w)
                c.release([cur_w])
            return debts
        w = c.alloc1()
        maj_into(c, t, a, cur, w)
        sum_update(c, t, a, cur)
        if cur_w is not None:
            debts[cur_i] = c.hmr(cur_w)
            c.release([cur_w])
        cur, cur_w, cur_i = (w, 0), w, i + 1
    # n == 1
    _xor_into(c, cur, tl[0][0])
    return debts


def _maj_gate(c, cl, t, a):
    """Cuccaro MAJ: (c, t, a) -> (c^a, t^a, maj) ; cl, t, a are plain wires (no negations)."""
    c.cx(a, t)
    c.cx(a, cl)
    c.ccx(cl, t, a)


def _uma_gate(c, cl, t, a):
    """Cuccaro UMA (2-CNOT form): restores a and c, writes the sum into t."""
    c.ccx(cl, t, a)
    c.cx(a, cl)
    c.cx(cl, t)


def row_add_clean(c, T, A, cin=None, repay=None, nscratch=None):
    """T += A + cin (mod 2^n) with no phase debt, A[n-1] None, repaying `repay` {i: bit}.
    Carries c_1..c_{n-2}: the lowest h maj-carries with wire operands are stored on the operand wires (Cuccaro MAJ,
    restored by UMA), the others held on scratch (free erasure); the top carry is written into T[n-1] directly.
    nscratch: max scratch to use (default: all free)."""
    n = len(T)
    assert A[n - 1] is None
    repay = dict(repay or {})
    if n == 1:
        _xor_into(c, cin, T[0])
        return
    kinds = _carries_plan(T, A, cin)
    chain = [i for i in range(n - 2) if kinds[i] == 'maj']          # carries c_{i+1} needing storage
    avail = c.nfree() if nscratch is None else min(nscratch, c.nfree())
    need = len(chain)
    h = max(0, need - avail)
    # MAJ-store the lowest h chain carries; they must have wire operands and consecutive positions from the bottom
    majpos = []
    cin_is_const = not is_wire(cin)
    for i in chain:
        if len(majpos) >= h:
            break
        if i == 0 and cin_is_const:
            continue                      # c_1 from a constant carry-in: keep it on scratch
        if not (is_wire(A[i]) and A[i][1] == 0):
            continue
        majpos.append(i)
    if len(majpos) < h:
        raise AssertionError(f'not enough MAJ-able positions: need {h}, have {majpos}')
    # positions processed by MAJ must form a prefix where every position below also is MAJ or trivial
    tl = [(w, 0) for w in T]
    carries = [cin]
    held = {}       # i+1 -> ('scr', wire) | ('maj', operand wire)
    majset = set(majpos)
    # upward pass
    majstack = []
    for i in range(n - 1):
        t, a, ci = tl[i], A[i], carries[i]
        last = (i == n - 2)
        if kinds[i] == 'triv':
            consts = [l for l in (t, a, ci) if not is_wire(l)]
            s = sum(1 if l == 1 else 0 for l in consts)
            wires = [l for l in (t, a, ci) if is_wire(l)]
            nxt = None if s == 0 else (1 if s == 2 else wires[0])
            if last:
                carries.append(nxt)
                break
            carries.append(nxt)
            continue
        if last:
            carries.append(('TOP',))
            break
        if i in majset:
            # need c_i as a plain wire for MAJ
            if not is_wire(ci):
                raise AssertionError('MAJ with constant carry-in')
            if ci[1]:
                c.x(ci[0])
            _maj_gate(c, ci[0], t[0], a[0])
            majstack.append((i, ci))
            held[i + 1] = ('maj', a[0])
            carries.append((a[0], 0))
            if (i + 1) in repay:                 # repay now: the next MAJ XORs a_{i+1} into this wire
                _repay(c, (a[0], 0), repay.pop(i + 1))
        else:
            w = c.alloc1()
            maj_into(c, t, a, ci, w)
            held[i + 1] = ('scr', w)
            carries.append((w, 0))
            if (i + 1) in repay:
                _repay(c, (w, 0), repay.pop(i + 1))
    for i, b in repay.items():
        if i == n - 1 and carries[n - 1] == ('TOP',):
            raise AssertionError('debt on top carry')
        _repay(c, carries[i], b)
    # top position
    i = n - 2
    t, a, ci = tl[i], A[i], carries[i]
    if carries[n - 1] == ('TOP',):
        if i in majset:
            raise AssertionError('top carry cannot be MAJ-stored')
        maj_into(c, t, a, ci, tl[n - 1][0])
    else:
        _xor_into(c, carries[n - 1], tl[n - 1][0])
    # downward: positions n-2 .. 0 (UMA in place at MAJ positions)
    majci = {i: ci for (i, ci) in majstack}
    for i in range(n - 2, -1, -1):
        t, a, ci = tl[i], A[i], carries[i]
        if i in majset:
            cil = majci[i]
            _uma_gate(c, cil[0], t[0], a[0])
            if cil[1]:
                c.x(cil[0])
            continue
        sum_update(c, t, a, ci)
        if (i + 1) in held and held[i + 1][0] == 'scr':
            w = held[i + 1][1]
            m = c.hmr(w)
            maj_phase(c, m, t, True, a, ci)
            c.release([w])


def row_undo(c, T, A, cin=None, debts=None, nscratch=None):
    complement(c, T)
    row_add_clean(c, T, A, cin, repay=debts, nscratch=nscratch)
    complement(c, T)
