# SPDX-License-Identifier: Apache-2.0
"""M3(b): gate-exact in-place 11-digit non-restoring isqrt  M -> (s_odd, r),  simulated bit-packed
on ALL 3,145,728 normalised M in [2^20, 2^22) (a superset of the legal n).

Layout: 22 data wires + 1 wire for the first sign (constant 0, so it is clean again at the end).
Step j (2..11): T = 4 R + pair;  R' = T + ((Q xor ~sigma) << 2 | 3)  on j+2 wires (mod 2^(j+2)).
The old sign wire is left untouched and IS the new root bit (stored complemented), so no quotient
wire is ever allocated.  The operand has constant low bits 1,1,0, so a step costs exactly j ANDs.

Three adder realisations (identical arithmetic, different clean-wire budgets):
  gidney  : all carries alive, top-down HMR uncompute            -> j ANDs,  j clean wires
  rolling : carry measured (HMR) as soon as the next one exists   -> j ANDs,  2 clean wires,
            leaves a phase debt (-1)^(m . carry) that the REVERSE pass repays for free when the
            same carry reappears (carries of T+O equal carries of ~(T+O)+O)
  cdkm    : in-place MAJ/UMA on the operand wires                 -> 2j-2 Toffolis, 2 clean wires
Phase debts are tracked exactly (random outcome per input per measurement) and must cancel.
"""
import time
import numpy as np
import v2lib as L

t0 = time.time()
N = 3 << 20
M = np.arange(1 << 20, 1 << 22, dtype=np.int32)
rng = np.random.default_rng(20261227)


class S2(L.Sim):
    def __init__(self, nw, n):
        super().__init__(nw, n)
        self.debt = np.zeros(self.W, dtype=np.uint64)
        self.maxclean = 0

    def hmr(self, t):
        m = rng.integers(0, 1 << 64, size=self.W, dtype=np.uint64)
        self.debt ^= m & self.w[t]
        self.w[t][:] = 0
        return m

    def repay(self, m, t):                 # classically controlled Z: free
        self.debt ^= m & self.w[t]


def adder(sim, T, O, sg, pool, mode, debts, key):
    """T (list of wires, LSB first, len j+2) += operand with bits [1, 1, 0, O..., ~sg].
    O = operand wires for positions 3..j.  pool = clean wires.  debts: dict key->mask."""
    j = len(T) - 2
    assert len(O) == j - 2
    p0, p1, t2, top = T[0], T[1], T[2], T[-1]
    used = 0

    def c2_compute(w):
        sim.x(p0); sim.x(p1); sim.and_c(p0, p1, w); sim.x(w); sim.x(p0); sim.x(p1)

    def c2_uncompute(w):
        sim.x(w); sim.x(p0); sim.x(p1); sim.and_un(p0, p1, w); sim.x(p0); sim.x(p1)

    def low_write():
        sim.cx(p0, p1); sim.x(p1); sim.x(p0)

    if mode == "gidney":
        cw = pool[:j]                                   # c2, c3, ..., c_{j+1}
        used = j
        c2_compute(cw[0])
        sim.and_c(t2, cw[0], cw[1])                      # c3
        for i in range(3, j + 1):                        # c_{i+1} = c ^ (a^c)(b^c)
            c, a, b, nw = cw[i - 2], T[i], O[i - 3], cw[i - 1]
            sim.cx(c, a); sim.cx(c, b); sim.and_c(a, b, nw); sim.cx(c, nw)
        for kk, w in enumerate(cw):
            if (key, kk + 2) in debts:
                sim.repay(debts.pop((key, kk + 2)), w)
        sim.cx(cw[j - 1], top); sim.cx(sg, top); sim.x(top)
        for i in range(j, 2, -1):
            c, a, b, nw = cw[i - 2], T[i], O[i - 3], cw[i - 1]
            sim.cx(c, nw); sim.and_un(a, b, nw); sim.cx(c, b); sim.cx(b, a)
        sim.and_un(t2, cw[0], cw[1]); sim.cx(cw[0], t2)
        c2_uncompute(cw[0]); low_write()
    elif mode == "rolling":
        used = 2
        a_, b_ = pool[0], pool[1]
        c2_compute(a_); low_write()                      # low bits no longer needed for c3
        sim.and_c(t2, a_, b_)                            # c3
        sim.cx(a_, t2)
        debts[(key, 2)] = sim.hmr(a_)
        cur, free = b_, a_
        for i in range(3, j + 1):
            a, b = T[i], O[i - 3]
            sim.cx(cur, a); sim.cx(cur, b); sim.and_c(a, b, free); sim.cx(cur, free)
            sim.cx(cur, b); sim.cx(b, a)                 # operand restored, sum written
            debts[(key, i)] = sim.hmr(cur)
            cur, free = free, cur
        sim.cx(cur, top); sim.cx(sg, top); sim.x(top)
        debts[(key, j + 1)] = sim.hmr(cur)
    elif mode == "cdkm":
        used = 2
        w2, w3 = pool[0], pool[1]
        c2_compute(w2)
        if (key, 2) in debts:
            sim.repay(debts.pop((key, 2)), w2)
        sim.and_c(t2, w2, w3)
        if (key, 3) in debts:
            sim.repay(debts.pop((key, 3)), w3)
        c = w3
        for i in range(3, j + 1):                        # MAJ: carry lands on the operand wire
            a, b = O[i - 3], T[i]
            sim.cx(a, b); sim.cx(a, c); sim.ccx(c, b, a)
            if (key, i + 1) in debts:
                sim.repay(debts.pop((key, i + 1)), a)
            c = a
        sim.cx(c, top); sim.cx(sg, top); sim.x(top)
        for i in range(j, 2, -1):                        # UMA
            a, b = O[i - 3], T[i]
            c = O[i - 4] if i > 3 else w3
            sim.ccx(c, b, a); sim.cx(a, c); sim.cx(c, b)
        sim.and_un(t2, w2, w3); sim.cx(w2, t2)
        c2_uncompute(w2); low_write()
    sim.maxclean = max(sim.maxclean, used)


def run(fwd_mode, rev_mode):
    sim = S2(23 + 11, N)
    for i in range(22):
        sim.load(i, ((M >> i) & 1).astype(bool))
    z, pool = 22, list(range(23, 34))
    debts = {}
    # ---- forward
    sim.tag = "fwd"
    sim.x(20); sim.cx(20, 21)                            # R_1 = top pair - 1, sigma_1 = z = 0
    R = [20, 21, z]
    Qs = []                                              # older sign wires (root bits, complemented)
    hist = []
    for j in range(2, 12):
        T = [22 - 2 * j, 23 - 2 * j] + R                 # len j+3, top = sigma_{j-1}
        sg = T[-1]
        for q in Qs:
            sim.cx(sg, q)
        adder(sim, T[:-1], list(Qs), sg, pool, fwd_mode, debts, j)
        for q in Qs:
            sim.cx(sg, q)
        hist.append((T, list(Qs)))
        Qs = [sg] + Qs
        R = T[:-1]
    # ---- check the bijection
    r = sim.value(R, np.int32)
    r[r >= (1 << 12)] -= (1 << 13)
    s = sim.value(Qs, np.int32)                          # complemented root bits 1..10
    s = (((~s) & 1023) << 1) | 1
    sref = (L.isqrt_vec(M) | 1).astype(np.int32)
    ok = bool((s == sref).all() and (r == M - sref * sref).all())
    rng_ = (int(r.min()), int(r.max()), int(s.min()), int(s.max()))
    del r, s, sref
    z_const = not sim.nonzero(z)                         # sigma_1 wire still 0
    fwd = sim.tof
    # ---- reverse (X-conjugated same adder)
    sim.tag = "rev"
    for (T, Q0) in reversed(hist):
        sg = T[-1]
        Tl = T[:-1]
        for q in Q0:
            sim.cx(sg, q)
        for t in Tl:
            sim.x(t)
        adder(sim, Tl, list(Q0), sg, pool, rev_mode, debts, len(Tl) - 2)
        for t in Tl:
            sim.x(t)
        for q in Q0:
            sim.cx(sg, q)
    sim.cx(20, 21); sim.x(20)
    back = bool((sim.value(list(range(22)), np.int32) == M).all())
    clean = not any(sim.nonzero(w) for w in [z] + pool)
    debt_zero = not sim._any(sim.debt) and not debts
    return dict(fwd_mode=fwd_mode, rev_mode=rev_mode, bijection_ok=ok, restored=back, scratch_clean=clean,
                phase_debt_cancelled=debt_zero, sigma1_wire_constant=z_const,
                toffoli_fwd=fwd, toffoli_rev=sim.tof - fwd, toffoli_round_trip=sim.tof,
                clean_wires_needed=sim.maxclean, wires_total=22 + sim.maxclean,
                r_min=rng_[0], r_max=rng_[1], s_min=rng_[2], s_max=rng_[3])


OUT = {"inputs": N, "configs": []}
for fm, rm in (("gidney", "gidney"), ("rolling", "gidney"), ("rolling", "cdkm"), ("cdkm", "cdkm")):
    r_ = run(fm, rm)
    OUT["configs"].append(r_)
    print(r_, flush=True)

# closed forms for other digit counts (same construction): fwd = sum_{j=2..m} j
OUT["closed_form"] = {
    f"m={m}": dict(fwd_gidney_or_rolling=sum(range(2, m + 1)), rev_cdkm=sum(2 * j - 2 for j in range(2, m + 1)))
    for m in range(4, 12)}
OUT["seconds"] = round(time.time() - t0, 1)
L.dump("m3b_results.json", OUT)
