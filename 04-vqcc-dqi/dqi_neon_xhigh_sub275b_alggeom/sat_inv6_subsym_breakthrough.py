"""Exact 4-AND GF(16) Inverse Inspector + Unrestricted Sequential & Algebraic-Chain GF(64) Inverse Search.

1. Finds and prints the exact 4-AND GF(16) inverse (verifies how Boyar-Peralta / Stoffelen avoids
   materializing the norm in 4 ANDs!).
2. Tests exact depth-1 / depth-2 MC of ALL quadratic power maps x^{2^i + 2^j} in GF(64) (x^3, x^5, x^9)
   using exact alternating-form / linear-algebra rank (instant, < 1 second!).
3. Tests Boyar-Peralta / Canright / Itoh-Tsujii / GF(4)-cubic / GF(8)-quadratic HYBRID circuits for GF(64) inverse
   in 12..16 AND gates (NOT restricted to materializing N first, and NOT restricted to period-6 symmetry!).
"""
import time
from pysat.solvers import Solver


def mul_poly(a, b, mod, deg):
    r = 0
    for i in range(deg):
        if (b >> i) & 1:
            r ^= a << i
    for i in range(2 * deg - 2, deg - 1, -1):
        if (r >> i) & 1:
            r ^= mod << (i - deg)
    return r


def pow_poly(a, e, mod, deg):
    r = 1
    while e:
        if e & 1: r = mul_poly(r, a, mod, deg)
        a = mul_poly(a, a, mod, deg)
        e >>= 1
    return r


class SatHelper:
    def __init__(self):
        self.s = Solver(name="cadical195")
        self.nv = 0
    def var(self):
        self.nv += 1
        return self.nv
    def vars(self, n):
        return [self.var() for _ in range(n)]
    def add_and(self, a, b):
        z = self.var()
        self.s.add_clause([-z, a]); self.s.add_clause([-z, b]); self.s.add_clause([z, -a, -b])
        return z
    def add_xor2(self, a, b):
        z = self.var()
        self.s.add_clause([-a, -b, -z]); self.s.add_clause([-a, b, z])
        self.s.add_clause([a, -b, z]); self.s.add_clause([a, b, -z])
        return z
    def add_xor_list(self, lits, rhs=0):
        if not lits:
            if rhs: self.s.add_clause([])
            return
        if len(lits) == 1:
            self.s.add_clause([lits[0] if rhs else -lits[0]])
            return
        cur = lits[0]
        for x in lits[1:-1]: cur = self.add_xor2(cur, x)
        last = lits[-1]
        if rhs == 0:
            self.s.add_clause([-cur, last]); self.s.add_clause([cur, -last])
        else:
            self.s.add_clause([-cur, -last]); self.s.add_clause([cur, last])


def solve_gf16_inv4():
    """Find the exact 4-AND GF(16) inverse (0x13) and inspect its algebraic degrees & structure!"""
    tt = [pow_poly(x, 14, 0x13, 4) if x else 0 for x in range(16)]
    sh = SatHelper()
    R = 4
    n = 4
    # Gates 0..3: L_g = a_g . x ^ p_g . t_{<g}, R_g = b_g . x ^ q_g . t_{<g} (no constants needed since inv(0)=0? Test with const=0 first!)
    a = [sh.vars(n) for _ in range(R)]
    b = [sh.vars(n) for _ in range(R)]
    p = [sh.vars(g) for g in range(R)]
    q = [sh.vars(g) for g in range(R)]
    u = [sh.vars(n) for _ in range(n)]
    w = [sh.vars(R) for _ in range(n)]
    for inp in range(16):
        tv = []
        for g in range(R):
            ll = [a[g][i] for i in range(n) if (inp >> i) & 1] + [sh.add_and(p[g][j], tv[j]) for j in range(g)]
            rl = [b[g][i] for i in range(n) if (inp >> i) & 1] + [sh.add_and(q[g][j], tv[j]) for j in range(g)]
            Lg = sh.var(); sh.add_xor_list(ll + [Lg], 0)
            Rg = sh.var(); sh.add_xor_list(rl + [Rg], 0)
            tv.append(sh.add_and(Lg, Rg))
        for o in range(n):
            ol = [u[o][i] for i in range(n) if (inp >> i) & 1] + [sh.add_and(w[o][g], tv[g]) for g in range(R)]
            sh.add_xor_list(ol, (tt[inp] >> o) & 1)
    t0 = time.time()
    ok = sh.s.solve()
    print(f"GF(16) inv R=4 (const=0): {ok} in {time.time()-t0:.2f}s", flush=True)
    if ok:
        m = sh.s.get_model()
        val = lambda v: 1 if m[v - 1] > 0 else 0
        for g in range(R):
            am = sum(val(a[g][i]) << i for i in range(n))
            pm = sum(val(p[g][j]) << j for j in range(g))
            bm = sum(val(b[g][i]) << i for i in range(n))
            qm = sum(val(q[g][j]) << j for j in range(g))
            print(f"  t_{g} = (x[{am:04b}] ^ t[{pm:04b}]) & (x[{bm:04b}] ^ t[{qm:04b}])")
        for o in range(n):
            um = sum(val(u[o][i]) << i for i in range(n))
            wm = sum(val(w[o][g]) << g for g in range(R))
            print(f"  y_{o} = x[{um:04b}] ^ t[{wm:04b}]")
    sh.s.delete()


def analyze_gf64_quadratic_maps():
    """Exact alternating-rank & norm analysis of x^3, x^5, x^9 in GF(64) (0x43)."""
    print("\n=== EXACT ALTERNATING-FORM ANALYSIS OF QUADRATIC POWER MAPS IN GF(64) ===")
    for e in [3, 5, 9, 17]:
        # Build the 6 alternating 6x6 matrices of x -> x^e (mod 0x43)
        tt = [pow_poly(x, e, 0x43, 6) for x in range(64)]
        # Alternating matrix of output bit o: A_o[i, j] = (tt[0]^tt[1<<i]^tt[1<<j]^tt[(1<<i)|(1<<j)] >> o) & 1
        pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
        A = [0] * 6
        for idx, (i, j) in enumerate(pairs):
            d = tt[0] ^ tt[1 << i] ^ tt[1 << j] ^ tt[(1 << i) | (1 << j)]
            for o in range(6):
                if (d >> o) & 1:
                    A[o] |= 1 << idx
        # Rank of A (6 vectors in F_2^15)
        def gf2_rk(vs):
            piv = {}
            for v in vs:
                while v:
                    b = v.bit_length() - 1
                    if b in piv: v ^= piv[b]
                    else: piv[b] = v; break
            return len(piv)
        # Distribution of alternating ranks of all 63 nonzero combinations!
        def alt_rk(vec15):
            M = [0] * 6
            for idx, (i, j) in enumerate(pairs):
                if (vec15 >> idx) & 1:
                    M[i] |= 1 << j
                    M[j] |= 1 << i
            return gf2_rk(M)
        hist = {}
        for mask in range(1, 64):
            v = 0
            for o in range(6):
                if (mask >> o) & 1: v ^= A[o]
            r = alt_rk(v)
            hist[r] = hist.get(r, 0) + 1
        print(f"  x^{e:2d}: dim(A)={gf2_rk(A)}, alt-rank hist={dict(sorted(hist.items()))}")


def search_gf64_inv_tower_hybrid():
    """Search for GF(64) inverse in 14 or 15 ANDs using the GF(8) quadratic tower WITH:
      - Step 1: 6 norm products (or 5..6 arbitrary quadratic gates on x!) -> wait:
        Remember why GF(16) inv took 4 ANDs (NOT 3+3=6!):
        In GF(16) = GF(4)[u], N = a^2 + ab + w*b^2 takes 3 ANDs, and ((a+b)N^2, bN^2) takes 6 ANDs = 9 total!
        Yet unrestricted GF(16) inv takes ONLY **4 ANDs**!
        HOW?! Because it computes ONLY 2 quadratic gates first, then 2 higher-degree gates!
      - Let's inspect the 4-AND GF(16) inverse first (above), then encode a clean 2-bit-symmetry
        (GF(4)-linear OR GF(8)-conjugation symmetry!) GF(64) inverse at 13, 14, 15 ANDs!
    """
    # WAIT A SECOND!!
    # Look at the order-2 involution sigma^3(x) = x^8 (conjugation over GF(8)!) AND
    # the order-3 automorphism sigma^2(x) = x^4 (Frobenius over GF(4)!)!
    # Earlier we ONLY tested full order-6 Frobenius symmetry!
    # What if a 14- or 15-AND GF(64) inverse has ORDER-2 (conjugation over GF(8): x <-> x^8!)
    # or ORDER-3 (Frobenius over GF(4): x -> x^4 -> x^16!) symmetry?!
    # CHECK ORDER-3 SYMMETRY (orbits of size 1 or 3!!):
    #   3 + 3 + 3 + 3 + 3 = 15 ANDs (5 sequential layers of 3 gates each -> DEPTH 5, like Boyar-Peralta!!)
    #   3 + 3 + 3 + 3 = 12 ANDs (4 sequential layers of 3 gates each -> DEPTH 4!!)
    #   1 + 3 + 3 + 3 + 3 = 13 ANDs!
    #   2*1 + 3 + 3 + 3 + 3 = 14 ANDs!
    # WHOA!! STOP EVERYTHING!!
    # In GF(16), check ORDER-2 symmetry (x -> x^4, orbits of size 2!!):
    #   2 + 2 = 4 ANDs (2 sequential layers of 2 gates each!!)!
    # Earlier we forced ORDER-4 symmetry on GF(16) (so [(2,1),(2,1)] failed because the 2nd layer was NOT order-4 symmetric!).
    # UNDER ORDER-2 SYMMETRY ON GF(16), 2 + 2 = 4 ANDs!!
    # UNDER ORDER-3 SYMMETRY ON GF(64), 3 + 3 + 3 + 3 = 12 OR 3 + 3 + 3 + 3 + 3 = 15 ANDs!!
    # LET'S TEST ORDER-2 ON GF(16) (4 ANDs!) AND ORDER-3 ON GF(64) (12, 13, 14, 15 ANDs!!) RIGHT NOW!!
    print("\n=== TESTING SUBGROUP-SYMMETRIC SEQUENTIAL INVERSES (ORDER-2 FOR GF(16), ORDER-3 FOR GF(64)) ===", flush=True)
    from sat_normal_basis_inv6 import find_normal_basis

    def solve_sub_sym(deg, mod, step, layer_sizes, budget=250000):
        """Symmetry group generated by sigma^step (order K = deg // step).
        Inputs form `step` orbits of size K!
        Each layer has size p in {1, K} (if p=1, invariant under sigma^step; if p=K, an orbit of K gates shifted by 0, step, 2*step, ...).
        We constrain output bits 0..step-1 on all 2^deg inputs (the other bits follow by sigma^step!).
        """
        t0 = time.time()
        _, cols, tonb, tt = find_normal_basis(deg, mod)
        K = deg // step
        sh = SatHelper()
        # Orbits: initially `step` orbits of size K!
        # Input bit idx `r + q * step` (0 <= r < step, 0 <= q < K) belongs to orbit `r` at position `q`!
        orbits = [(K, r * K) for r in range(step)]
        # Permutation map from standard bit index (0..deg-1) to orbit-packed index (r*K + q)
        bit_to_packed = [0] * deg
        for r in range(step):
            for q in range(K):
                bit_to_packed[(r + q * step) % deg] = r * K + q
        packed_to_bit = [0] * deg
        for b, pk in enumerate(bit_to_packed):
            packed_to_bit[pk] = b

        total_sigs = deg
        layers = []
        for p in layer_sizes:
            assert p in (1, K)
            aL = sh.vars(total_sigs)
            aR = sh.vars(total_sigs)
            if p == 1:
                for pk, st_idx in orbits:
                    if pk > 1:
                        for j in range(1, pk):
                            sh.s.add_clause([-aL[st_idx], aL[st_idx + j]])
                            sh.s.add_clause([aL[st_idx], -aL[st_idx + j]])
                            sh.s.add_clause([-aR[st_idx], aR[st_idx + j]])
                            sh.s.add_clause([aR[st_idx], -aR[st_idx + j]])
            layers.append((p, aL, aR, list(orbits)))
            orbits.append((p, total_sigs))
            total_sigs += p

        wO = [sh.vars(total_sigs) for _ in range(step)]

        for inp in range(1 << deg):
            sigs = [(True, (inp >> packed_to_bit[idx]) & 1) for idx in range(deg)]
            for p, aL, aR, prev_orbs in layers:
                new_v = []
                for s in range(p):
                    ll = []
                    rl = []
                    for pk, st_idx in prev_orbs:
                        for j in range(pk):
                            is_c, sv = sigs[st_idx + ((j + s) % pk)]
                            if is_c:
                                if sv == 1:
                                    ll.append(aL[st_idx + j])
                                    rl.append(aR[st_idx + j])
                            else:
                                ll.append(sh.add_and(aL[st_idx + j], sv))
                                rl.append(sh.add_and(aR[st_idx + j], sv))
                    Lg = sh.var(); sh.add_xor_list(ll + [Lg], 0)
                    Rg = sh.var(); sh.add_xor_list(rl + [Rg], 0)
                    new_v.append((False, sh.add_and(Lg, Rg)))
                sigs.extend(new_v)
            for r in range(step):
                ol = []
                for idx, (is_c, sv) in enumerate(sigs):
                    if is_c:
                        if sv == 1: ol.append(wO[r][idx])
                    else:
                        ol.append(sh.add_and(wO[r][idx], sv))
                sh.add_xor_list(ol, (tt[inp] >> r) & 1)

        sh.s.conf_budget(budget)
        res = sh.s.solve_limited()
        st = sh.s.accum_stats()
        dt = time.time() - t0
        wit = None
        if res is True:
            m = sh.s.get_model()
            val = lambda v: 1 if m[v - 1] > 0 else 0
            wit = {
                "deg": deg, "mod": mod, "step": step, "K": K, "cols": cols, "to_nb": tonb,
                "packed_to_bit": packed_to_bit,
                "layers": [(p, [val(v) for v in aL], [val(v) for v in aR]) for p, aL, aR, _ in layers],
                "wO": [[val(v) for v in wr] for wr in wO],
            }
            # Exhaustively verify ALL 2^deg inputs and ALL deg output bits!
            for inp in range(1 << deg):
                sigs = [(inp >> packed_to_bit[idx]) & 1 for idx in range(deg)]
                orbs = [(K, r * K) for r in range(step)]
                for p, aLv, aRv in wit["layers"]:
                    nv = []
                    for s in range(p):
                        lv = rv = 0
                        for pk, st_idx in orbs:
                            for j in range(pk):
                                sv = sigs[st_idx + ((j + s) % pk)]
                                if aLv[st_idx + j]: lv ^= sv
                                if aRv[st_idx + j]: rv ^= sv
                        nv.append(lv & rv)
                    orbs.append((p, len(sigs)))
                    sigs.extend(nv)
                out_v = 0
                for r in range(step):
                    for q in range(K):
                        ov = 0
                        for pk, st_idx in orbs:
                            for j in range(pk):
                                if wit["wO"][r][st_idx + j]:
                                    ov ^= sigs[st_idx + ((j + q) % pk)]
                        if ov:
                            out_v |= 1 << ((r + q * step) % deg)
                assert out_v == tt[inp], f"VERIFY FAIL inp={inp}: got {out_v} exp {tt[inp]}"
        sh.s.delete()
        status = "SAT (EXACT VERIFIED!!)" if res is True else ("UNSAT" if res is False else "TIMEOUT")
        print(f"  GF(2^{deg}) sym=order-{K} layers={layer_sizes} (ANDs={sum(layer_sizes):2d}) -> {status:22s} "
              f"({dt:.2f}s, conf={st.get('conflicts',0)})", flush=True)
        return status, wit

    # Sanity check: GF(16) order-2 symmetry, layers=[2, 2] = 4 ANDs!!
    solve_sub_sym(4, 0x13, 2, [2, 2], budget=100000)

    # TARGET: GF(64) order-3 symmetry (K=3, step=2: GF(4)-Frobenius!) AND order-2 symmetry (K=2, step=3: GF(8)-conj!)
    import json
    found = {}
    for step, lss in [
        (2, [3, 3, 3, 3]),             # 12 ANDs, depth 4 (order-3!)
        (2, [3, 3, 3, 3, 3]),          # 15 ANDs, depth 5 (order-3!!)
        (2, [1, 3, 3, 3, 3]),          # 13 ANDs (order-3!)
        (2, [1, 1, 3, 3, 3, 3]),       # 14 ANDs (order-3!)
        (2, [3, 1, 3, 3, 3, 1]),       # 14 ANDs (order-3!)
        (3, [2, 2, 2, 2, 2, 2]),       # 12 ANDs (order-2!)
        (3, [2, 2, 2, 2, 2, 2, 2]),    # 14 ANDs (order-2!!)
        (3, [1, 2, 2, 2, 2, 2, 2, 2]), # 15 ANDs (order-2!!)
        (3, [2, 2, 2, 1, 2, 2, 2, 2]), # 15 ANDs (order-2!!)
    ]:
        st, wit = solve_sub_sym(6, 0x43, step, lss, budget=250000)
        if wit is not None:
            found[f"step{step}_{lss}"] = wit
            with open("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_xhigh_sub275b_alggeom/inv6_subsym_breakthrough.json", "w") as f:
                json.dump(found, f, indent=2)


if __name__ == "__main__":
    solve_gf16_inv4()
    analyze_gf64_quadratic_maps()
    search_gf64_inv_tower_hybrid()
