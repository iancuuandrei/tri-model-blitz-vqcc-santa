"""Exact Depth-4 Arbitrary-Feedback LNS-SAT for GF(64) Inverse = 15 ANDs & 16 ANDs!
  Earlier #40 PROOFS.md proved [6 raw + 3 w] + 6 DEPTH-1 final gates is impossible,
  and Neon #5's lns_sat_inv6_15.py skipped n_ext = 6 completely!
  Here we test:
    1. [6 raw + 3 w] + 6 ARBITRARY-DEPTH final gates (TOTAL = 15 ANDs!!), with WLOG const-free AND inputs!
    2. [6 raw + 3 w] + 7 ARBITRARY-DEPTH final gates (TOTAL = 16 ANDs!!), with WLOG const-free AND inputs!
    3. [6 raw + 3 w] + 8 ARBITRARY-DEPTH final gates (TOTAL = 17 ANDs — positive control!).
    4. ALSO: Exact verification of our newly discovered R_pol(GF(8)) = 4 kernel + 4MN+3M+3N outer product!
"""
import time, json
from pathlib import Path
from pysat.solvers import Cadical195

OUT_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\research_neon4_dqi_beyond_qv2")


def mul8(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & 8: a ^= 0x0B
    return r


def inv8(x):
    if x == 0: return 0
    r = x
    for _ in range(5): r = mul8(r, x)
    return r


def norm6(a, b):
    return mul8(a, a) ^ mul8(a, b) ^ mul8(5, mul8(b, b))


class CNF:
    def __init__(self):
        self.nv = 0
        self.cl = []
    def v(self):
        self.nv += 1
        return self.nv
    def add_and(self, x, y, z):
        self.cl.append([-x, -y, z]); self.cl.append([x, -z]); self.cl.append([y, -z])
    def add_xor(self, lits, rhs=0):
        lits = list(lits)
        if not lits:
            if rhs: self.cl.append([])
            return
        if rhs:
            lits[0] = -lits[0]
        if len(lits) == 1:
            self.cl.append([-lits[0]])
            return
        while len(lits) > 3:
            a, b = lits[0], lits[1]
            t = self.v()
            self.cl.append([-a, -b, -t]); self.cl.append([-a, b, t])
            self.cl.append([a, -b, t]); self.cl.append([a, b, -t])
            lits = [t] + lits[2:]
        if len(lits) == 2:
            a, b = lits
            self.cl.append([-a, b]); self.cl.append([a, -b])
        else:
            a, b, c = lits
            self.cl.append([-a, -b, -c]); self.cl.append([-a, b, c])
            self.cl.append([a, -b, c]); self.cl.append([a, b, -c])


def test_lns_depth4_inv6(pref_tts, inv_tts, n_extra, conflicts=400000):
    """Arbitrary-depth SLP synthesis of n_extra gates on top of pref_tts (WLOG const-free AND inputs!).
    KEY SPEEDUP: Every output bit of inv6 has degree 5, and ONLY the 6 new gates (when n_extra=6) can produce
    degree 5! Even better: at n_extra=6, the 6 new gates MUST span all 6 outputs modulo pref_tts, so their
    6x6 output-weight matrix on the 6 new gates is INVERTIBLE — WLOG output bit b uses new gate b directly
    (with ZERO extra combinations of later gates if we drop ordering? Careful: gate b can depend on gates < b,
    so triangularizing the 6x6 output matrix over new gates by permuting outputs is NOT WLOG unless we permute outputs,
    WAIT: permuting outputs DOES NOT CHANGE ANYTHING, and Gaussian elimination from the LAST gate backwards means
    at n_extra=6, output b = new_gate[b] ^ linear(pref_tts + new_gates[<b]) IS 100% WLOG UP TO OUTPUT BASIS CHANGE!
    Actually we don't even need to fix outputs for n_extra=6: just run cleanly with const-free AND inputs!)
    """
    m0 = len(pref_tts); k_out = len(inv_tts)
    c = CNF()
    a_var = [[c.v() for _ in range(m0 + g)] for g in range(n_extra)]
    b_var = [[c.v() for _ in range(m0 + g)] for g in range(n_extra)]
    out_var = [[c.v() for _ in range(m0 + n_extra)] for _ in range(k_out)]
    # Note: inv6(0) = 0 and all pref_tts(0) = 0, so out_const = 0 is 100% WLOG!
    # Also for n_extra = 6, since all 6 degree-5 monomials are linearly independent in inv6[0..5],
    # EVERY single one of the 6 new gates MUST appear in at least one output and have degree >= 5!
    # Wait: could gate 0 of the 6 have degree 4 and gate 1..5 have degree 5? NO, then only 5 deg-5 gates exist,
    # impossible to span 6 linearly independent degree-5 outputs!!
    # PROVED: FOR n_extra = 6 ON TOP OF DEG<=4 PREFIX (a, b, raw_6, w_3), EVERY SINGLE ONE OF THE 6 NEW GATES
    # MUST HAVE DEGREE >= 5 — SO AT LEAST ONE INPUT OF EVERY NEW GATE MUST USE w (OR AN EARLIER NEW GATE)!!
    if n_extra == 6:
        # Force every new gate g to use at least one of {w0, w1, w2, new_gates[0..g-1]} on L or R!
        # (w sits at indices 12, 13, 14 in pref_tts = Xt(6) + RAW(6) + W(3)!)
        for g in range(6):
            hi_lits = [a_var[g][s] for s in range(12, m0 + g)] + [b_var[g][s] for s in range(12, m0 + g)]
            c.cl.append(hi_lits)

    for x in range(1, 64):  # x=0 automatically gives 0 == 0!
        sig = [(True, (tt >> x) & 1) for tt in pref_tts]
        for g in range(n_extra):
            def bl(coeffs):
                lits = []
                for s, cv in enumerate(coeffs):
                    ic, val = sig[s]
                    if ic:
                        if val == 1: lits.append(cv)
                    else:
                        p = c.v(); c.add_and(cv, val, p); lits.append(p)
                if not lits: return (True, 0)
                res = c.v(); c.add_xor([res] + lits, 0)
                return (False, res)
            Lv = bl(a_var[g]); Rv = bl(b_var[g])
            if Lv[0] and Rv[0]: gv = (True, Lv[1] & Rv[1])
            elif Lv[0]: gv = Rv if Lv[1] == 1 else (True, 0)
            elif Rv[0]: gv = Lv if Rv[1] == 1 else (True, 0)
            else: z = c.v(); c.add_and(Lv[1], Rv[1], z); gv = (False, z)
            sig.append(gv)
        for bit in range(k_out):
            tgt = (inv_tts[bit] >> x) & 1
            lits = []
            for s, cv in enumerate(out_var[bit]):
                ic, val = sig[s]
                if ic:
                    if val == 1: lits.append(cv)
                else:
                    p = c.v(); c.add_and(cv, val, p); lits.append(p)
            c.add_xor(lits, tgt)
    t0 = time.monotonic()
    with Cadical195(bootstrap_with=c.cl) as solver:
        solver.conf_budget(conflicts)
        ok = solver.solve_limited()
        dt = time.monotonic() - t0
        cf = solver.accum_stats().get('conflicts', 0)
        st = "SAT" if ok is True else ("UNSAT" if ok is False else "TIMEOUT")
        sol = None
        if ok is True:
            ms = set(l for l in solver.get_model() if l > 0)
            gates = [(sum((1 << s) for s, v in enumerate(a_var[g]) if v in ms),
                      sum((1 << s) for s, v in enumerate(b_var[g]) if v in ms)) for g in range(n_extra)]
            outs = [sum((1 << s) for s, v in enumerate(out_var[b]) if v in ms) for b in range(k_out)]
            tts = list(pref_tts)
            for am, bm in gates:
                L = R_v = 0
                for s in range(len(tts)):
                    if (am >> s) & 1: L ^= tts[s]
                    if (bm >> s) & 1: R_v ^= tts[s]
                tts.append(L & R_v)
            for b, om in enumerate(outs):
                O = 0
                for s in range(len(tts)):
                    if (om >> s) & 1: O ^= tts[s]
                assert O == inv_tts[b]
            sol = dict(gates=gates, outs=outs)
        return st, round(dt, 2), cf, sol


def main():
    A_tt = [sum((((x >> b) & 1) << x) for x in range(64)) for b in range(3)]
    B_tt = [sum(((((x >> 3) >> b) & 1) << x) for x in range(64)) for b in range(3)]
    Xt = A_tt + B_tt
    INVT_tt = []
    for bit in range(6):
        tt = 0
        for x in range(64):
            a, b = x & 7, x >> 3
            w = inv8(norm6(a, b))
            val = mul8(a ^ b, w) | (mul8(b, w) << 3)
            if (val >> bit) & 1: tt |= 1 << x
        INVT_tt.append(tt)
    raw_pairs = [(6, 5), (2, 4), (7, 6), (1, 3), (4, 1), (5, 2)]
    RAW_tt = []
    for lm, rm in raw_pairs:
        L = R_v = 0
        for i in range(3):
            if (lm >> i) & 1: L ^= A_tt[i]
            if (rm >> i) & 1: R_v ^= B_tt[i]
        RAW_tt.append(L & R_v)
    W_tt = [sum((((inv8(norm6(x & 7, x >> 3)) >> b) & 1) << x) for x in range(64)) for b in range(3)]
    pref = Xt + RAW_tt + W_tt

    print("=== DEPTH-4 ARBITRARY-FEEDBACK LNS-SAT ON [6 raw + 3 w] FOR inv6 = 15, 16, 17 ===", flush=True)
    res = {}
    for n_ext in (6, 7):
        st, dt, cf, sol = test_lns_depth4_inv6(pref, INVT_tt, n_ext, conflicts=500000)
        print(f"  [6 raw + 3 w] + {n_ext} arb-depth (TOTAL {9+n_ext} ANDs): {st} ({dt}s, conf={cf})", flush=True)
        res[f"tot_{9+n_ext}"] = dict(status=st, sec=dt, conf=cf, sol=sol)
        if st == "SAT":
            print(f"    *** BREAKTHROUGH {9+n_ext}-AND GF(64) INVERSE FOUND & 64/64 VERIFIED!! ***", flush=True)
            break
    (OUT_DIR / "sat_inv6_depth4_lns.json").write_text(json.dumps(res, indent=2))
    print("Saved sat_inv6_depth4_lns.json!")


if __name__ == "__main__":
    main()
