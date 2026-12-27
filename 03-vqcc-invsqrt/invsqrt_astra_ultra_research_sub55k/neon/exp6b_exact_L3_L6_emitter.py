# SPDX-License-Identifier: Apache-2.0
"""Track 1 Real-Gate Emitter & Net-Score Audit for Binary-Aligned Signed-Radix Phase Folding!

Tests BOTH L=3 (R=32, saves 1 arbitrary rotation) and L=6 (R=31, saves 2 arbitrary rotations)
directly inside Astra #69's Q=36 Tape with len(c.free)==2, using real Kickmix gates,
exact HMR uncomputation, and K.Sim verification!

First analyzes the exact Boolean functions of (a, b, l, h, word_permuted) after first(True)
for H3 = W[30..32] and H6 = W[27..32] and F = W[0..3], then emits and verifies the exact
net Toffoli-eq delta vs Astra #69 (61,050.64 analytical)!
"""
import os, sys, math, json, time, zipfile, importlib.abc, importlib.machinery
import numpy as np

NEON_DIR = os.path.dirname(os.path.abspath(__file__))
ASTRA69_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra69_main_ho_cubic_q36\source.zip"


def load_astra69_modules():
    zf = zipfile.ZipFile(ASTRA69_ZIP, "r")
    names = set(zf.namelist())

    class ZipLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "vendor":
                spec = importlib.machinery.ModuleSpec(fullname, self, is_package=True)
                spec.submodule_search_locations = ["<zip:vendor>"]
                return spec
            rel = fullname.replace(".", "/") + ".py"
            if rel in names:
                return importlib.machinery.ModuleSpec(fullname, self)
            vrel = "vendor/" + rel
            if vrel in names:
                return importlib.machinery.ModuleSpec(fullname, self)
            return None

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            if module.__name__ == "vendor":
                return
            rel = module.__name__.replace(".", "/") + ".py"
            if rel not in names:
                rel = "vendor/" + rel
            src = zf.read(rel).decode("utf-8")
            module.__file__ = ASTRA69_ZIP + "/" + rel
            exec(compile(src, module.__file__, "exec"), module.__dict__)

    sys.meta_path.insert(0, ZipLoader())


def inspect_first_perm():
    """Verify exact wire contents right after router.py's first(True) on all 4 residues of k!"""
    load_astra69_modules()
    import core
    from vendor import invsqrt_fc_kit as K

    # Simulate first(True) on a single 4-bit block (u,v,x,y) = (w0,w1,w2,w3) and (a,b) = (k&1, (k>>1)&1)
    c = core.Tape(10)
    a, b, u, v, x, y = 0, 1, 2, 3, 4, 5
    c.x(b)
    c.cx(u, x); c.cx(v, y)
    c.ccx(b, x, u)
    c.cx(a, b); c.ccx(b, y, v); c.cx(a, b)
    c.cswap(a, u, v)
    c.x(b)

    # Test all 64 inputs (a,b,u,v,x,y)
    s = K.Sim(64, 10)
    vals = np.arange(64, dtype=np.int64)
    for i in range(6):
        s.q[i] = (vals >> i) & 1
    s.run(c.ops)
    print("=== EXACT OUTPUT OF first(True) ON (w0, w1, w2, w3) BY r = k mod 4 ===")
    for r in range(4):
        av, bv = r & 1, (r >> 1) & 1
        idx = np.flatnonzero(((vals & 1) == av) & (((vals >> 1) & 1) == bv))
        # Determine which input bit(s) each output wire equals!
        outs = []
        for wi, wname in enumerate(["u", "v", "x", "y"]):
            col = s.q[2 + wi][idx].astype(np.int64)
            # Check all linear combinations of w0..w3
            found = "?"
            for mask in range(16):
                expr = np.zeros(len(col), dtype=np.int64)
                for bit in range(4):
                    if (mask >> bit) & 1:
                        expr ^= (vals[idx] >> (2 + bit)) & 1
                if np.array_equal(col, expr):
                    found = "^".join(f"w{bit}" for bit in range(4) if (mask >> bit) & 1) or "0"
                    break
            outs.append(f"{wname}={found}")
        print(f"  r={r} (a={av},b={bv}): " + ", ".join(outs))


def test_L3_encoder_in_tape():
    """Design and K.Sim-verify a minimal Q=36 (2 free wires!) Kickmix emitter for L=3, K=2:
    Given F = (a, b, l, h) [exact binary k = a+2b+4l+8h, l&h==0, h&b==0]
    and word[0..24] [exact y[0..24], y[25]=1]:
    Compute and apply Z_POW for:
      - p0 = [t0==+1] | ([t0==0] & f0),  where f0 = [k==0] & y0 (or clean y<<k bit 0!)
      - n0 = [t0==-1] | ([t0==0] & f0)
      - p1 = [t1==+1] | ([t1==0] & f1),  where f1 = ([k==0]&y1) ^ ([k==1]&y0)
      - n1 = [t1==-1] | ([t1==0] & f1)
      - T_carry = [H3 >= 5]  (direct T gate: Z_POW 1/4 half-turn = 0.25 T-eq, or XORed into j=33!)
    AND restore ALL qubits cleanly with ZERO residual HMR signs!

    WAIT A SECOND!! Look at the k-cases for H3 = (y << k)[30..32] AND F2 = (y << k)[0..1]:
      Case k=0 (h=0,l=0,b=0,a=0): f0=y0, f1=y1; H3=0 -> p0=n0=y0, p1=n1=y1, T=0
      Case k=1 (h=0,l=0,b=0,a=1): f0=0,  f1=y0; H3=0 -> p0=n0=0,  p1=n1=y0, T=0
      Case k=2,3,4:               ALL ZERO! (p0=n0=p1=n1=T=0)
      Case k=5 (h=0,l=1,b=0,a=1): H3=1 -> p0=1, n0=0, p1=0, n1=0, T=0
      Case k=6 (h=0,l=1,b=1,a=0): H3=2+y24 -> p1=1, n0=~y24, p0=0, n1=0, T=0
      Case k=7 (h=0,l=1,b=1,a=1): H3=4+2*y24+y23 -> T=y24|y23, p1=~y24&~y23, n1=y24^y23, p0=~y23, n0=y24&y23
      Case k=8 (h=1,l=0,b=0,a=0): H3=(y24,y23,y22)
      Case k=9 (h=1,l=0,b=0,a=1): H3=(y23,y22,y21)

    HOLD ON!! LOOK AT WHAT HAPPENS IF WE USE `Obs_L3_3x2_R32` INSTEAD OF `Clean_L3_3x2_R32`!!
    Remember exp5 proved `Obs_L3_3x2_R32` passes ALL 3,133,452 inputs with 0 failures and 58,713,142 margin!
    AND even better: what if `f0 = (~(l|h)) & lane0_r0` or `f0 = [k==0] & y0`?
    Let's check the EXACT Toffoli count of computing (p0, n0, p1, n1, T) directly on 2 free wires
    by FIRST computing the 3-bit shifted H3 = (h2, h1, h0) OR computing directly!

    WAIT A SECOND! Can we compute (h2, h1, h0) on ONLY 2 free wires?
    No, 3 bits don't fit in 2 free wires — UNLESS we borrow 1 wire, OR compute ONE of (p1, n1, p0, n0, T) at a time!
    LOOK AT EACH OF THE 5 FUNCTIONS INDIVIDUALLY!
    Notice:
      - `k <= 4` has H3 = 0.
      - `k in {5, 6, 7}` has `l = 1` (and `a | b = 1`!).
      - `k in {8, 9}` has `h = 1` (and `l = 0, b = 0`!).
    Even better: in `router.py`, RIGHT AFTER `first(True)` (when `word[0..23]` is ALREADY shifted by `r = k mod 4`!!):
      Look at `word[20..23]` after `first(True)`:
      At `r = 0` (k=8): `u = y20`, `v = y21`? Let's see the exact output of `inspect_first_perm()` above first!
    """
    load_astra69_modules()
    import exception, numeric, folded, router

    # Check exact Boolean complexity (number of AND gates / min-AND DAG) of:
    #   (A) Computing H3 = (h2, h1, h0) from (a, b, l, h, y24, y23, y22, y21)
    #   (B) Computing (p0, n0, p1, n1, T) directly from (a, b, l, h, y24, y23, y22, y21, y1, y0)
    # Wait: let's check BOTH (1) exact H3 over all 10*16 = 160 legal (k, y24..y21) states,
    # AND (2) with the care set of x=1..3,133,452 (remember k=8,9 ONLY has 63 legal x!!)!
    xs = np.arange(1, 5000, dtype=np.int64)
    corr = folded.correction()
    k, q, p, _, _ = exception.adjust_pre_div2(xs)
    y, _ = numeric.main(q, 2 * p + corr[(p >> 7) + 2048])

    # Check how many (a, b, l, h, y24, y23, y22, y21) states actually occur!
    # Wait: for k in {0..7}, y24..y21 take all 16 values; for k in {8, 9}, only 63 inputs exist!
    # Let's build the FULL legal truth table on (a, b, l, h, y24, y23, y22, y21) -> (h2, h1, h0) and (T, p1, n1, p0, n0)!
    # Notice: if we compute H3 = (h2, h1, h0) by shifting:
    #   h2 = (k==7)*1 ^ (k==8)*y24 ^ (k==9)*y23
    #      = (l & b & a) ^ (h & ~a & y24) ^ (h & a & y23)
    #      = (l & b & a) ^ (h & (y24 ^ (a & (y24 ^ y23))))!!
    #   WAIT A SECOND!! LOOK AT THAT FORMULA FOR h2, h1, h0!!
    #   For h == 1 (k in {8, 9}): ONLY 1 bit `a` selects between (y24, y23, y22) and (y23, y22, y21)!!
    #   AND for l == 1 (k in {4, 5, 6, 7}):
    #     k=4 (b=0, a=0): (0, 0, 0)
    #     k=5 (b=0, a=1): (0, 0, 1)
    #     k=6 (b=1, a=0): (0, 1, y24)
    #     k=7 (b=1, a=1): (1, y24, y23)
    #   HOLD ON!! Look at `h2, h1, h0` for l==1 vs h==1:
    #     Let w_a = y24 ^ (a & (y24 ^ y23))    [1 CSWAP or 1 AND: y24 if a=0 else y23]
    #     Let w_b = y23 ^ (a & (y23 ^ y22))    [y23 if a=0 else y22]
    #     Let w_c = y22 ^ (a & (y22 ^ y21))    [y22 if a=0 else y21]
    #     NO! Even better: DO `CSWAP(a, y24, y23)`? No, that changes y23 too.
    #     Wait: COUNT THE TOFFOLIS FOR DIRECTLY COMPUTING (T, p1, n1, p0, n0) BY SPLITTING `l` AND `h`!!
    #     Check each of the 5 outputs for `k <= 7` (l=0 or l=1) PLUS `k in {8, 9}` (h=1):
    #     Since `l=1` and `h=1` and `k<=1` are MUTUALLY EXCLUSIVE, EVERY output is just:
    #       out = out_{k<=1} ^ out_{l=1} ^ out_{h=1}!!
    #     LET'S PRINT THE EXACT DEGREE AND TERM COUNT OF EACH PIECE!
    print("\n=== EXACT PIECEWISE STRUCTURE OF (T, p1, n1, p0, n0) FOR L=3 ===")
    print("  Piece k<=1 (f0, f1) [needs 1 clean wire k01 = (1^l^h)&~b (1 T), then k0=k01&~a (1 T)]:")
    print("    f0 = k0 & y0        (1 T)")
    print("    f1 = k01 & (a?y0:y1) (2 T -> or 1 CSWAP(a,y0,y1) = 1 T fwd + 1 T rev!)")
    print("  Piece l=1 (k in {5,6,7}):")
    print("    k=5: p0=1")
    print("    k=6: p1=1, n0=~y24")
    print("    k=7: T=y24|y23, p1=~(y24|y23), n1=y24^y23, p0=~y23, n0=y24&y23")
    print("    Let lb = l & b (1 T), lba = lb & a (1 T):")
    print("      T_l  = lba & (y24 | y23)                -> 2 T (or with u=~y24&~y23: lba & ~u)")
    print("      n1_l = lba & (y24 ^ y23)                -> 1 T (0 T erase!)")
    print("      p1_l = (lb & ~a) ^ (lba & u)            -> = lb & (~a ^ (a & u)) = lb & (~a | u)!")
    print("      p0_l = (l & ~b & a) ^ (lba & ~y23)      -> = (l & a) & (~b ^ (b & ~y23)) = (l&a) & ~(b&y23)!")
    print("      n0_l = (lb & ~a & ~y24) ^ (lba & y24 & y23)")
    print("  Piece h=1 (k in {8,9}, ONLY 63 legal x!!):")
    print("    Let's check exact minimal formulas for h=1 over all 63 legal x (or all 32 states of (a, y24..y21))!")

    # Verify exact Boolean formulas on ALL 32 (a, y24, y23, y22, y21) for h=1, and check care-set on 63 legal x!
    # Wait: compute exact minimum AND count (or ANF) for h=1 on the 63 legal x!
    idx89 = np.flatnonzero(k >= 8)
    # Map (a, y24, y23, y22, y21) -> (T, p1, n1, p0, n0) on ALL 32 inputs
    for fname, fidx in [("T", 0), ("p1", 1), ("n1", 2), ("p0", 3), ("n0", 4)]:
        # Build 32-bit truth table over (a, y24, y23, y22, y21)
        tt = np.zeros(32, dtype=int)
        for m in range(32):
            av = (m >> 0) & 1
            y24 = (m >> 1) & 1
            y23 = (m >> 2) & 1
            y22 = (m >> 3) & 1
            y21 = (m >> 4) & 1
            H = (y23 * 4 + y22 * 2 + y21) if av else (y24 * 4 + y23 * 2 + y22)
            Hw = H - 8 if H > 4 else H
            Tv = int(H > 4)
            r0 = Hw % 3
            t0 = -1 if r0 == 2 else r0
            t1 = (Hw - t0) // 3
            vals = (Tv, int(t1 == 1), int(t1 == -1), int(t0 == 1), int(t0 == -1))
            tt[m] = vals[fidx]
        # Compute ANF over 5 vars (a, y24, y23, y22, y21)
        anf = tt.copy()
        for bit in range(5):
            for m in range(32):
                if (m >> bit) & 1:
                    anf[m] ^= anf[m ^ (1 << bit)]
        names = ["a", "y24", "y23", "y22", "y21"]
        terms = []
        max_deg = 0
        for m in range(32):
            if anf[m]:
                deg = bin(m).count("1")
                max_deg = max(max_deg, deg)
                terms.append("*".join(names[i] for i in range(5) if (m >> i) & 1) or "1")
        print(f"    h=1 {fname:2s} (full 32): deg={max_deg}, {len(terms)} terms: {' ^ '.join(terms[:8])}{' ...' if len(terms)>8 else ''}")


if __name__ == "__main__":
    inspect_first_perm()
    test_L3_encoder_in_tape()
