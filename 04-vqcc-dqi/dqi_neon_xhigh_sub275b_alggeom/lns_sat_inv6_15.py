"""Targeted Breakthrough SAT Hunter for GF(64) Inverse <= 15 ANDs (and <= 16 ANDs!):
  Part 1: Exact MC(H) where H(x) = x^21 in GF(4) (2-bit cubic norm of GF(64)!) — fast SAT!
  Part 2: Exact LNS-SAT starting from #40's verified 17-AND circuit (inverse17.py):
          - Test keeping 6 raw products and replacing (3 inv3 + 8 final = 11 gates) with 9 or 10 FREE gates (15 or 16 ANDs total!)!
          - Test keeping 0 raw products on layer 1 but using Boyar-Peralta / GF(64) tower hints!
  Part 3: Symmetry-broken unrestricted GF(64) inverse at R=15 with allow_const=True & False:
          - WLOG by Aut(GF(64)) x GF(64)* (order 378), fix Gate 0's left mask = 1 (bit 0)!
          - Also test fixing Gate 0 = (1, 2) and Gate 1 using layer-1/layer-2 profile inspired by GF(16) inv R=5 ([1, 2, 2])!
"""
import time, json
from pathlib import Path
from pysat.solvers import Cadical195


def mul64(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & 64: a ^= 0x43
    return r


def pow64(a, e):
    r = 1
    p = a
    while e:
        if e & 1: r = mul64(r, p)
        p = mul64(p, p)
        e >>= 1
    return r


def inv64(x):
    return 0 if x == 0 else pow64(x, 62)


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


def solve_slp_from_prefix(prefix_tts, target_tts, n_extra, allow_const=False, conflicts=500000,
                          fix_first_gate=None, max_depth_masks=None):
    """Synthesize n_extra arbitrary AND gates on top of prefix_tts (each a 64-bit truth table int)
    to span target_tts (list of 64-bit truth table ints) via free XOR (+ const if allow_const).
    """
    m0 = len(prefix_tts)
    k_out = len(target_tts)
    c = CNF()
    a_var = [[c.v() for _ in range(m0 + g)] for g in range(n_extra)]
    b_var = [[c.v() for _ in range(m0 + g)] for g in range(n_extra)]
    cL = [c.v() if allow_const else None for _ in range(n_extra)]
    cR = [c.v() if allow_const else None for _ in range(n_extra)]
    out_var = [[c.v() for _ in range(m0 + n_extra)] for _ in range(k_out)]
    out_c = [c.v() if allow_const else None for _ in range(k_out)]

    if fix_first_gate is not None:
        lm, rm = fix_first_gate
        for s in range(m0):
            c.cl.append([a_var[0][s] if (lm >> s) & 1 else -a_var[0][s]])
            if rm is not None:
                c.cl.append([b_var[0][s] if (rm >> s) & 1 else -b_var[0][s]])
        if allow_const:
            c.cl.append([-cL[0]])
            if rm is not None:
                c.cl.append([-cR[0]])

    if max_depth_masks is not None:
        # max_depth_masks[g] = bitmask of allowed input signals for gate g
        for g, mask in enumerate(max_depth_masks):
            for s in range(m0 + g):
                if not ((mask >> s) & 1):
                    c.cl.append([-a_var[g][s]])
                    c.cl.append([-b_var[g][s]])

    for x in range(64):
        sig = [(True, (tt >> x) & 1) for tt in prefix_tts]
        for g in range(n_extra):
            def build_lin(coeffs, cvar):
                lits = []
                if cvar is not None:
                    lits.append(cvar)
                for s, cv in enumerate(coeffs):
                    is_c, val = sig[s]
                    if is_c:
                        if val == 1:
                            lits.append(cv)
                    else:
                        p = c.v()
                        c.add_and(cv, val, p)
                        lits.append(p)
                if not lits:
                    return (True, 0)
                res = c.v()
                c.add_xor([res] + lits, 0)
                return (False, res)
            Lv = build_lin(a_var[g], cL[g])
            Rv = build_lin(b_var[g], cR[g])
            if Lv[0] and Rv[0]:
                gv = (True, Lv[1] & Rv[1])
            elif Lv[0]:
                gv = Rv if Lv[1] == 1 else (True, 0)
            elif Rv[0]:
                gv = Lv if Rv[1] == 1 else (True, 0)
            else:
                z = c.v()
                c.add_and(Lv[1], Rv[1], z)
                gv = (False, z)
            sig.append(gv)

        for bit in range(k_out):
            tgt = (target_tts[bit] >> x) & 1
            lits = []
            if out_c[bit] is not None:
                lits.append(out_c[bit])
            for s, cv in enumerate(out_var[bit]):
                is_c, val = sig[s]
                if is_c:
                    if val == 1:
                        lits.append(cv)
                else:
                    p = c.v()
                    c.add_and(cv, val, p)
                    lits.append(p)
            c.add_xor(lits, tgt)

    t0 = time.monotonic()
    with Cadical195(bootstrap_with=c.cl) as solver:
        solver.conf_budget(conflicts)
        res = solver.solve_limited()
        dt = time.monotonic() - t0
        cf = solver.accum_stats().get('conflicts', 0)
        if res is True:
            mod = set(l for l in solver.get_model() if l > 0)
            gates = []
            for g in range(n_extra):
                am = sum((1 << s) for s, v in enumerate(a_var[g]) if v in mod)
                bm = sum((1 << s) for s, v in enumerate(b_var[g]) if v in mod)
                cl = 1 if (cL[g] is not None and cL[g] in mod) else 0
                cr = 1 if (cR[g] is not None and cR[g] in mod) else 0
                gates.append((am, cl, bm, cr))
            outs = []
            for bit in range(k_out):
                om = sum((1 << s) for s, v in enumerate(out_var[bit]) if v in mod)
                oc = 1 if (out_c[bit] is not None and out_c[bit] in mod) else 0
                outs.append((om, oc))
            # Verify all 64 inputs bit-exact!
            tts = list(prefix_tts)
            for am, cl, bm, cr in gates:
                L = ((1 << 64) - 1) if cl else 0
                R = ((1 << 64) - 1) if cr else 0
                for s in range(len(tts)):
                    if (am >> s) & 1: L ^= tts[s]
                    if (bm >> s) & 1: R ^= tts[s]
                tts.append(L & R)
            for bit, (om, oc) in enumerate(outs):
                O = ((1 << 64) - 1) if oc else 0
                for s in range(len(tts)):
                    if (om >> s) & 1: O ^= tts[s]
                assert O == target_tts[bit], f"Verify fail bit {bit}"
            return "SAT", dt, cf, (gates, outs)
        return ("UNSAT" if res is False else "TIMEOUT"), dt, cf, None


def main():
    # Build input truth tables x0..x5 in GF(64) mod 0x43
    X_tt = [sum((((x >> b) & 1) << x) for x in range(64)) for b in range(6)]
    INV_tt = [sum((((inv64(x) >> b) & 1) << x) for x in range(64)) for b in range(6)]

    # Part 1: Exact MC of H(x) = x^21 in GF(4) (2 bits!)
    # Find GF(4) basis {1, w} inside GF(64)
    w4 = next(x for x in range(2, 64) if (mul64(x, x) ^ x ^ 1) == 0)
    H_vals = [pow64(x, 21) for x in range(64)]
    assert set(H_vals) == {0, 1, w4, w4 ^ 1}
    # Map {0, 1, w4, w4^1} -> 0, 1, 2, 3
    mp = {0: 0, 1: 1, w4: 2, w4 ^ 1: 3}
    H_tt = [sum((((mp[H_vals[x]] >> b) & 1) << x) for x in range(64)) for b in range(2)]
    print("=== 1. EXACT MC OF CUBIC NORM H(x) = x^21 (GF(64) -> GF(4), 2 BITS!) ===", flush=True)
    for r in (4, 5, 6, 7, 8):
        st, dt, cf, sol = solve_slp_from_prefix(X_tt, H_tt, r, allow_const=True, conflicts=300000, fix_first_gate=(1, None))
        print(f"  MC(x^21) <= {r} (const=1): {st} ({dt:.2f}s, conf={cf})", flush=True)
        if st == "SAT":
            print(f"    FOUND {r}-AND CIRCUIT FOR H=x^21! gates={sol[0]}", flush=True)
            break

    # Part 2: LNS-SAT on #40's 17-AND circuit (6 raw + 3 inv3 + 8 final)!
    # Build exact tower basis from inverse19/inverse17: x = a + h*b, a,b in GF(8) mod 0xB, h^2 = h + 5
    def mul8(a, b):
        r = 0
        while b:
            if b & 1: r ^= a
            b >>= 1; a <<= 1
            if a & 8: a ^= 0xB
        return r
    def inv8(x):
        if x == 0: return 0
        r = x
        for _ in range(5): r = mul8(r, x)
        return r
    def norm6(a, b):
        return mul8(a, a) ^ mul8(a, b) ^ mul8(5, mul8(b, b))
    # Truth tables in tower coordinates (a = x&7, b = x>>3)!
    A_tt = [sum((((x >> b) & 1) << x) for x in range(64)) for b in range(3)]
    B_tt = [sum(((((x >> 3) >> b) & 1) << x) for x in range(64)) for b in range(3)]
    Xt = A_tt + B_tt
    # Inverse in tower coordinates: (a + h*b)^{-1} = ((a+b)*w, b*w) where w = inv8(norm6(a,b))
    INVT_tt = []
    for bit in range(6):
        tt = 0
        for x in range(64):
            a, b = x & 7, x >> 3
            w = inv8(norm6(a, b))
            lo, hi = mul8(a ^ b, w), mul8(b, w)
            val = lo | (hi << 3)
            if (val >> bit) & 1: tt |= 1 << x
        INVT_tt.append(tt)
    # 6 raw products of #40 inverse17: raw = [(6,5),(2,4),(7,6),(1,3),(4,1),(5,2)]
    raw_pairs = [(6, 5), (2, 4), (7, 6), (1, 3), (4, 1), (5, 2)]
    RAW_tt = []
    for lm, rm in raw_pairs:
        L = 0
        for i in range(3):
            if (lm >> i) & 1: L ^= A_tt[i]
        R = 0
        for i in range(3):
            if (rm >> i) & 1: R ^= B_tt[i]
        RAW_tt.append(L & R)
    W_tt = [sum((((inv8(norm6(x & 7, x >> 3)) >> b) & 1) << x) for x in range(64)) for b in range(3)]

    print("\n=== 2. LNS-SAT ON #40 17-AND GF(64) INVERSE (6 raw + 3 w + 8 final = 17) ===", flush=True)
    # Test 2a: Keep 6 raw + 3 w (9 gates) -> can 7 free gates (total 16 ANDs!) finish inv6?!
    # (Remember #40 PROOFS.md proved 6 -> 15 is impossible for this prefix, NEVER proved 7 -> 16 impossible!!)
    for n_ext in (7,):
        for ac in (False, True):
            st, dt, cf, sol = solve_slp_from_prefix(Xt + RAW_tt + W_tt, INVT_tt, n_ext, allow_const=ac, conflicts=400000)
            print(f"  [6 raw + 3 w] + {n_ext} free gates (total {9+n_ext}, const={ac}): {st} ({dt:.2f}s, conf={cf})", flush=True)
            if st == "SAT":
                print(f"    *** BREAKTHROUGH {9+n_ext}-AND inv6 FOUND!! ***", flush=True)
                Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_xhigh_sub275b_alggeom\inv6_sat_breakthrough.json").write_text(
                    json.dumps(dict(total=9+n_ext, prefix="6raw+3w", const=ac, gates=sol[0], outs=sol[1]), indent=2)
                )

    # Test 2b: Keep ONLY 6 raw products (drop the 3 w gates!!) -> can 9 free gates (total 15!) or 10 (total 16!) finish inv6
    # WITHOUT materializing w = inv8(N) cleanly?!
    for n_ext in (9, 10):
        st, dt, cf, sol = solve_slp_from_prefix(Xt + RAW_tt, INVT_tt, n_ext, allow_const=True, conflicts=400000)
        print(f"  [6 raw ONLY] + {n_ext} free gates (total {6+n_ext}, const=1): {st} ({dt:.2f}s, conf={cf})", flush=True)
        if st == "SAT":
            print(f"    *** BREAKTHROUGH {6+n_ext}-AND inv6 FOUND!! ***", flush=True)
            Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_xhigh_sub275b_alggeom\inv6_sat_breakthrough.json").write_text(
                json.dumps(dict(total=6+n_ext, prefix="6raw_only", const=True, gates=sol[0], outs=sol[1]), indent=2)
            )
            break

    # Test 2c: Keep ONLY 3 w gates (3 ANDs for w = inv8(N), DROP the 6 raw products! Wait: w takes 9 ANDs if computed from scratch,
    # Wait: what if we compute N with 6 raw + 1 extra = 7 raw? No, test keeping 7 input quadratics (6 raw + 1 pure a*a'!) + 3 w + 5 = 15?!)
    # Check #40 PROOFS.md line 17: "Allowing all 15 input quadratics gives 35,217 admissible first factors!"
    # Test adding 1 or 2 pure-a / pure-b quadratics to RAW_tt + W_tt -> 7 raw + 3 w + 5 = 15 or 7 raw + 3 w + 6 = 16!!
    print("\n=== 3. TESTING 7-RAW (WITH PURE-A QUADRATIC!) + 3 W + 5/6 FINAL ===", flush=True)
    extra_quads = [A_tt[0] & A_tt[1], A_tt[1] & A_tt[2], B_tt[0] & B_tt[1]]
    for k_add, name in [(1, "a0*a1"), (2, "a0*a1,a1*a2")]:
        pref = Xt + RAW_tt + extra_quads[:k_add] + W_tt
        for n_ext in (15 - (9 + k_add), 16 - (9 + k_add)):
            if n_ext < 5: continue
            st, dt, cf, sol = solve_slp_from_prefix(pref, INVT_tt, n_ext, allow_const=False, conflicts=300000)
            print(f"  [{6+k_add} raw ({name}) + 3 w] + {n_ext} gates (total {9+k_add+n_ext}): {st} ({dt:.2f}s, conf={cf})", flush=True)
            if st == "SAT":
                print(f"    *** BREAKTHROUGH {9+k_add+n_ext}-AND inv6 FOUND!! ***", flush=True)
                Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_xhigh_sub275b_alggeom\inv6_sat_breakthrough.json").write_text(
                    json.dumps(dict(total=9+k_add+n_ext, prefix=name, gates=sol[0], outs=sol[1]), indent=2)
                )


if __name__ == "__main__":
    main()
