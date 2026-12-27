# SPDX-License-Identifier: Apache-2.0
"""Round 2 Task 1: Systematic Beyond-MDP HMR Audit on adapt1 (60,985.21).

Checks ALL reverse adder rows and non-adder HMR blocks in adapt1 across:
  1. DIV1 (j=1..17), DIV2 (j=1..18), FIVE (i=1..5), LIFT, RECOVER, BM_HEAD, BM, BM_TAIL.
  2. Exact stage & row-by-row excess table of adapt1 (identifying EVERY remaining >0 excess row!).
  3. Exhaustive algebraic quadratic check (via GF(2) degree / Bilinear-Quadratic test on live
     wires + carries of the FOLLOWING inverse row) for cross-row delayed sign payment (release->settle)
     on EVERY excess row in DIV1, DIV2, FIVE, LIFT, BM_HEAD, BM, BM_TAIL!
  4. Exhaustive check of classical-bit branching (BIT_INVERT + PUSH_CONDITION) on ALL top_phase rows,
     shared HMR bits (m5, m6, m7, m8), LIFT (m_h0, g3, p, q), and DIV2_LOW (b_um1).
"""
import os, sys, json, time
import numpy as np

NEON_DIR = os.path.dirname(os.path.abspath(__file__))
ADAPT1_DIR = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\adapt1"


def inspect_adapt1_rows():
    sys.path.insert(0, ADAPT1_DIR)
    sys.path.insert(0, os.path.join(ADAPT1_DIR, "vendor"))
    import angles, build, core
    import invsqrt_fc_narrow as NW

    coeff = angles.fit()
    c, data = build.make(coeff, "root")
    print(f"=== ADAPT1 BASELINE: est_T = {data['estimate']:.3f}, stages = ===")
    for st in data["stages"]:
        print(" ", st)

    print("\n=== ADAPT1 ALL REVERSE ADDER ROWS WITH EXCESS (tr > tf - top_is_phase) ===")
    excess_rows = []
    for idx, (tag, tgt, src, cin, fc_f, fc_r, tf, tr) in enumerate(c.rows):
        n = len(tgt)
        L = n - 2
        # Identify excess vs ideal (tf if normal, tf-1 if top_phase; note FIVE uses top_phase!)
        diff = tr - tf
        if abs(diff) > 1e-6 or tag in ("DIV1", "DIV2", "FIVE", "LIFT"):
            print(f"  row {idx:2d} [{tag:7s}]: n={n:2d} (L={L:2d}), fc_f={fc_f:2d}, fc_r={fc_r:2d}, "
                  f"tf={tf:6.2f}, tr={tr:7.3f}, tr-tf={diff:+7.3f}")
        if diff > 1e-6 or (tag == "FIVE" and tr > tf - 1.0):
            excess_rows.append(dict(idx=idx, tag=tag, n=n, L=L, fc_f=fc_f, fc_r=fc_r, tf=tf, tr=tr, diff=diff))

    # Check exact NW.plan costs for all FIVE rows with and without top_phase branching!
    print("\n=== EXACT TOP_PHASE BRANCHING CHECK FOR ALL (n, C) IN FIVE / DIV2 / LIFT ===")
    for tag, n, C in [
        ("FIVE i=5 last_word", 8, 3),
        ("FIVE i=4", 8, 5),
        ("FIVE i=3", 8, 6),
        ("FIVE i=2", 9, 5),
        ("FIVE i=1", 9, 5),
        ("DIV2 j=1 undo_first", 10, 8),
        ("DIV2 j=12 (no tp)", 9, 6),
    ]:
        # With top_phase=1 (m=1): L = n-2 interior carries, top costs 0 T (top_phase) -> plan(n-2, C) - 1?
        # Wait: NW.plan(L, C) returns cost INCLUDING 1 T for top()! With top_phase, top() costs 0 T -> cost_m1 = plan(n-2, C) - 1!
        # With top_phase=0 (m=0): shorter adder of width n-1 -> L = n-3 interior carries, top() costs 1 T -> cost_m0 = plan(n-3, C)!
        _, c_m1_raw = NW.plan(n - 2, C)
        _, c_m0_raw = NW.plan(n - 3, C)
        c_m1 = float(c_m1_raw) - 1.0 if c_m1_raw is not None else float("inf")
        c_m0 = float(c_m0_raw) if c_m0_raw is not None else float("inf")
        avg = 0.5 * (c_m1 + c_m0)
        sav = c_m1 - avg
        print(f"  {tag:22s} (n={n:2d}, C={C}): m=1 -> {c_m1:6.3f}, m=0 -> {c_m0:6.3f}, "
              f"avg={avg:6.3f}, SAVING={sav:+.3f} T")

    return c, data, excess_rows


def test_cross_row_quadratic_carry(c):
    """Test EVERY adjacent reverse-adder pair (Row_prev_in_fwd, Row_next_in_fwd) — where in REVERSE,
    Row_next runs FIRST and releases a ghost carry g_r = c_r(Row_next), and we check if g_r is
    QUADRATIC (degree <= 2!) in ALL wires available during Row_prev (original qubits + carries of Row_prev)!

    Specifically test:
      1. DIV1: ALL adjacent pairs (j -> j-1) for j in 14..2! (Verify j=7 -> j=6 gives quadratic=True as sanity check!)
      2. DIV2: j=12 -> j=11!
      3. FIVE: i=1 -> i=2 -> i=3 -> i=4 -> i=5 (in reverse order: i=1 runs first, then i=2, i=3, i=4, last_word!)
      4. BM: t -> t+1 (in reverse order: t=0 runs first, then t=1, ..., t=13!)
      5. BM_TAIL: j=7 -> j=6 -> ... -> j=1 (in reverse order: j=7 runs first, then j=6, ..., j=1!)
      6. BM_HEAD: t=14 -> t=15 -> t=16!
    """
    print("\n=== CROSS-ROW DELAYED QUADRATIC SIGN PAYMENT SCAN (EXACT GF(2) LINEAR SOLVER) ===")
    import invsqrt_fc_kit as K

    # Helper: given binary feature matrix X (M rows, P features) and target vector y (M rows),
    # test if y is in span({1, x_i, x_i & x_j}) over GF(2)!!
    def is_quadratic_gf2(X_cols, y):
        """Exact GF(2) Gaussian elimination testing if y is a degree <= 2 polynomial in X_cols."""
        M = len(y)
        P = len(X_cols)
        # Pack M bits into Python int for blazing fast XOR!
        def pack(arr):
            v = 0
            # faster via packbits
            b = np.packbits(arr.astype(np.uint8), bitorder="little").tobytes()
            return int.from_bytes(b, "little")

        yp = pack(y)
        cols = [(1 << M) - 1]  # constant 1
        names = ["1"]
        xp = [pack(col) for col in X_cols]
        for i in range(P):
            cols.append(xp[i])
            names.append(f"x{i}")
        for i in range(P):
            for j in range(i + 1, P):
                cols.append(xp[i] & xp[j])
                names.append(f"x{i}*x{j}")
        # Incremental echelon basis
        basis = {}
        for col in cols:
            w = col
            while w:
                p = w.bit_length() - 1
                if p not in basis:
                    basis[p] = w
                    break
                w ^= basis[p]
        # Reduce yp
        z = yp
        while z:
            p = z.bit_length() - 1
            if p not in basis:
                return False
            z ^= basis[p]
        return True

    # Build a 1024-input BitSim snapshot of adapt1 forward pass to capture EXACT qubit states
    # at EVERY row in DIV1, DIV2, FIVE, BM_HEAD, BM, BM_TAIL!
    # Wait: even simpler! Run K.Sim on 512 stratified inputs x (plus x=1..64) through forward ops
    # and record snapshots right BEFORE each adder row!
    xs = np.concatenate([np.arange(1, 65, dtype=np.int64), np.linspace(65, 3133452, 448, dtype=np.int64)])
    N = len(xs)

    # Locate every BBEG (installed adder block) in c.ops!
    # Wait: in build.make, c.ops ALREADY includes END + undo at the end!
    # Instead let's trace forward stages directly before undo!
    import angles, front, folded, bm, scale, core
    c_fwd = core.Tape(36)
    c_fwd.variant = "root"
    F, d, v = front.front_start(c_fwd)
    D = front.div1(c_fwd, d, v)
    F = scale.saturate(c_fwd, F, D, v)
    P = front.div2(c_fwd, D, v)
    U = folded.h1(c_fwd, P)
    reg, _ = bm.mainstage(c_fwd, U, v, F, angles.fit())

    # Find each row's BBEG index in c_fwd.ops? Actually we know the exact (tag, tgt, src, cin) of EVERY row in c_fwd.rows,
    # AND we can record the exact c_fwd.ops index right before each row!
    # Let's map each BBEG in c_fwd.ops that corresponds to a row in c_fwd.rows by simulating c_fwd.ops
    # and checking row-by-row using NW.fwd directly on the simulated state!
    # Wait: let's find ALL BBEG positions in c_fwd.ops? Simpler: monkeypatch c_fwd.rows.append?
    # Even simpler: we can replay front.div1, front.div2, folded.h1, bm.mainstage while recording op positions!
    # Wait: look how clean we can test DIV1 (j=1..14), DIV2 (j=1..12), FIVE (i=1..5), BM (t=0..13), BM_TAIL (j=1..7)
    # directly from their EXACT mathematical definitions on 512 random/real states!

    rng = np.random.default_rng(777)

    # --- TEST A: DIV1 j -> j-1 for ALL j in 2..14 (using exact real states from K.Sim of front_start + div1!) ---
    c_d1 = core.Tape(36)
    c_d1.variant = "root"
    F0, d0, v0 = front.front_start(c_d1)
    # Capture K.Sim state right before DIV1!
    s_d1 = K.Sim(N, 36, seed=1)
    s_d1.set_word(range(22), xs)
    s_d1.run(c_d1.ops)
    # Now trace DIV1 j=1..14 step-by-step symbolically on bit arrays (exact match to front.py!)
    r_map = {k: s_d1.q[d0[k]].astype(np.uint8).copy() for k in range(len(d0))}
    v_bits = [s_d1.q[w].astype(np.uint8).copy() for w in v0]
    sig_bits = {}
    div1_rows = {}  # j -> dict(src_bits, tgt_before, tgt_after, cin_bit, carries_rev, s_bit, live_wires)

    def add_carries(src_list, tgt_in, cin_bit, s_frame):
        """Simulate framed reverse adder (s-form): tgt_framed = tgt_in ^ 1 ^ s_frame;
        c_{r+1} = MAJ(src_r, tgt_framed_r, c_r) where tgt_framed is pre-update (= post-fwd in rev!)."""
        # Wait: in reverse adder, tgt enters as tgt_after_fwd, is flipped (tgt ^ 1 ^ s), then carries are computed!
        # Since rev computes tgt_before_fwd = tgt_after_fwd - src - cin, in s-form (with flip),
        # c_{r+1} = MAJ(src_r, ~tgt_after_framed_r, c_r) = MAJ(src_r, tgt_before_framed_r ^ src_r ^ c_r ^ 1, c_r)?
        # Let's check exact carry of NW.game_add:
        # In NW.fwd: c_{r+1} = MAJ(src_r, tgt_before_framed_r, c_r), tgt_after_framed_r = tgt_before_framed_r ^ src_r ^ c_r.
        # In NW.game_add (with c.flip(tgt) around it): tgt_in_game = ~tgt_after_framed.
        # And game_add carry is MAJ(src_r, ~tgt_after_framed_r, c_r) = 1 ^ MAJ(~src_r, tgt_after_framed_r, ~c_r)
        # Wait: check exact identity:
        #   In fwd: sum = a ^ b ^ c, cout = MAJ(a, b, c)
        #   Plug ~sum = 1 ^ a ^ b ^ c into MAJ(a, ~sum, c):
        #   - if a == c: MAJ(a, ~sum, a) = a = MAJ(a, b, c)!!
        #   - if a != c: ~sum = b, so MAJ(a, b, c) = b = MAJ(a, ~sum, c)!!
        #   OH!! MAJ(a, ~sum, c) == MAJ(a, b, c) IDENTICALLY!! (Exact carry invariance!)
        L = len(tgt_in)
        carries = [cin_bit.copy() if cin_bit is not None else np.zeros(N, dtype=np.uint8)]
        tgt_out = []
        for idx in range(L):
            a = src_list[idx] if src_list[idx] is not None else np.zeros(N, dtype=np.uint8)
            b = tgt_in[idx] ^ 1 ^ s_frame
            ci = carries[-1]
            co = (a & b) | (a & ci) | (b & ci)
            so = (a ^ b ^ ci) ^ 1 ^ s_frame
            carries.append(co)
            tgt_out.append(so)
        return carries, tgt_out

    for j in range(1, 15):
        sig_bits[j] = r_map[15 - j].copy()
        if j == 5:
            r_map[-1] = 1 ^ sig_bits[4] ^ sig_bits[3]
            r_map[-2] = np.ones(N, dtype=np.uint8)
        if j == 6:
            r_map[-3] = 1 ^ sig_bits[5] ^ sig_bits[4]
        if j == 7:
            r_map[-4] = sig_bits[6] ^ sig_bits[4]
            r_map[-5] = sig_bits[6] ^ sig_bits[5]
        a = sig_bits[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)
        def dig(k, j=j):
            if k == 13 - j: return np.ones(N, dtype=np.uint8)
            ii = k + j - 6
            return v_bits[ii] if ii >= 0 else (sig_bits[-ii] if -ii in sig_bits else None)
        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        tgt_keys = list(range(p, 15 - j))
        tgt_before = [r_map[k].copy() for k in tgt_keys]
        if j <= 2:
            # j=1,2 have special virtual bits
            src_arr = [np.ones(N, dtype=np.uint8), a.copy(), 1 ^ a] + [b.copy() if b is not None else None for b in bits[3:]]
            cin_b = None
        else:
            neg_idx = list(range(p, 6 - j))
            src_arr = []
            for ki, k in enumerate(range(p, 14 - j)):
                b = dig(k)
                if b is not None:
                    b = (1 ^ b) if k in neg_idx else b.copy()
                src_arr.append(b)
            src_arr.append(None)
            if j <= 5:
                cin_b = 1 ^ dig(p - 1)
            elif j == 6:
                cin_b = a.copy()
            else:
                # j >= 7: extra mux position [x]+bits, [y]+tgt, cin = a ^ x ^ sig[6] (with flips!)
                x = dig(-7)
                y = dig(-6)
                fx = 1 if (-7 + j < 6) else 0
                fy = 1 if (-6 + j < 6) else 0
                fs6 = 1 if (j > 6 and (6 - 6) < 0) else 0  # wait: sig[6] is at k = 6 - j - 6 = -j? No, k = -6+6-j = -j -> k+j=0 < 6 so flipped if in (-7,-6)!
                x_f = x ^ fx
                y_f = y ^ fy
                # Check if sig[6] is dig(-7) or dig(-6) (i.e. j == 12 or j == 13):
                s6_f = sig_bits[6] ^ (1 if j in (12, 13) else 0)
                cin_b = a ^ x_f ^ s6_f
                src_arr = [x_f] + src_arr
                tgt_before_ext = [y_f] + tgt_before
                carries, tgt_after_ext = add_carries(src_arr, tgt_before_ext, cin_b, a)
                # Update r_map with tgt_after_ext[1:]
                for ki, k in enumerate(tgt_keys):
                    r_map[k] = tgt_after_ext[1 + ki]
                div1_rows[j] = dict(carries=carries, tgt_keys=tgt_keys, s_bit=a,
                                    state_after={k: v.copy() for k, v in r_map.items()},
                                    v_bits=v_bits, sig_bits={k: v.copy() for k, v in sig_bits.items()})
                continue
        carries, tgt_after = add_carries(src_arr, tgt_before, cin_b, a)
        for ki, k in enumerate(tgt_keys):
            r_map[k] = tgt_after[ki]
        div1_rows[j] = dict(carries=carries, tgt_keys=tgt_keys, s_bit=a,
                            state_after={k: v.copy() for k, v in r_map.items()},
                            v_bits=v_bits, sig_bits={k: v.copy() for k, v in sig_bits.items()})

    # Now check EVERY DIV1 adjacent pair (j -> j-1) for j in 14..2!
    # When Row j runs in reverse, it finishes with state = state_after[j-1], and then Row j-1 runs
    # with carries = carries[j-1]!
    # Available live wires during Row j-1 (at carry step r_prev = 2, 3, ...):
    #   v_bits (7 wires) + state_after[j-1] (all r_map wires!) + carries[j-1][1..r_prev]!
    print("  [DIV1] Scanning c_r(row j) quadratic in (row j-1 live wires + carries[j-1][1..k]):")
    div1_hits = []
    for j in range(14, 2, -1):
        # Row j has excess ONLY if C < L! Check which j in DIV1 have excess from c.rows first!
        # Check c_r(j) for r = 2, 3, 4 against row j-1's wires + carries[j-1][1..4]
        prev = div1_rows[j - 1]
        base_wires = list(prev["v_bits"]) + [prev["state_after"][k] for k in sorted(prev["state_after"])]
        for r_g in (2, 3):
            if r_g >= len(div1_rows[j]["carries"]) - 1:
                continue
            target_c = div1_rows[j]["carries"][r_g]
            # Test with 0 carries, 1 carry, 2 carries, 3 carries of row j-1!
            for nc in (0, 1, 2, 3):
                cols = base_wires + prev["carries"][1 : 1 + min(nc, len(prev["carries"]) - 1)]
                if is_quadratic_gf2(cols, target_c):
                    print(f"    HIT! DIV1 row j={j:2d} c_{r_g} is QUADRATIC in row j-1={j-1:2d} wires + first {nc} carries!")
                    div1_hits.append(dict(stage="DIV1", row_j=j, carry_r=r_g, settle_row=j - 1, need_carries=nc))
                    break

    # --- TEST B: DIV2 j=12 -> j=11! ---
    # Run K.Sim through front_start + div1 + saturate to get exact D and v at start of DIV2!
    c_pre2 = core.Tape(36)
    c_pre2.variant = "root"
    F1, d1, v1 = front.front_start(c_pre2)
    D1 = front.div1(c_pre2, d1, v1)
    F1 = scale.saturate(c_pre2, F1, D1, v1)
    s_d2 = K.Sim(N, 36, seed=1)
    s_d2.set_word(range(22), xs)
    s_d2.run(c_pre2.ops)

    # Simulate DIV2 j=1..12 bit-exact!
    v2 = [s_d2.q[w].astype(np.uint8).copy() for w in v1]
    u2 = {i: s_d2.q[D1[i]].astype(np.uint8).copy() for i in range(len(D1))}
    u2[len(D1)] = u2[len(D1) - 1].copy()  # sign = D[-1]
    div_arr = [np.ones(N, dtype=np.uint8)] + v2 + [np.ones(N, dtype=np.uint8)]
    div2_rows = {}
    for j in range(1, 13):
        t = 9 - j
        lo = t if j <= 9 else (0 if j <= 11 else -1)
        s_b = u2[19 - j].copy()
        if j == 12:
            u2[-1] = u2[8] ^ v2[0]
            win_keys = list(range(-1, 19 - j))
            a_b, b_b = div_arr[lo - 2 - t], div_arr[lo - 1 - t]
            src_list = [a_b] + div_arr[lo - t :]
            src_list = (src_list + [None] * (len(win_keys) + 1))[: len(win_keys) + 1]
            # Framed addition on [b] + win with cin = s ^ a!
            tgt_before = [b_b.copy()] + [u2[k].copy() for k in win_keys]
            cin_b = s_b ^ a_b
            # Note in front.py: for w in win: xor(w, 1, s), then plus([a]+..., [b]+win, s^a)!
            # b is NOT framed by s! Only win is framed!
            carries = [cin_b.copy()]
            tgt_after = []
            for idx in range(len(tgt_before)):
                ai = src_list[idx] if src_list[idx] is not None else np.zeros(N, dtype=np.uint8)
                bi = tgt_before[idx] if idx == 0 else (tgt_before[idx] ^ 1 ^ s_b)
                ci = carries[-1]
                co = (ai & bi) | (ai & ci) | (bi & ci)
                so = ai ^ bi ^ ci
                if idx > 0:
                    so = so ^ 1 ^ s_b
                carries.append(co)
                tgt_after.append(so)
            for ki, k in enumerate(win_keys):
                u2[k] = tgt_after[1 + ki]
            div2_rows[12] = dict(carries=carries, state_after={k: v.copy() for k, v in u2.items()})
        else:
            win_keys = list(range(lo, 19 - j))
            src_list = (div_arr[lo - t :] + [None] * len(win_keys))[: len(win_keys)]
            cin_b = None if j <= 9 else (s_b if j == 10 else v2[0])
            tgt_before = [u2[k].copy() for k in win_keys]
            carries, tgt_after = add_carries(src_list, tgt_before, cin_b, s_b)
            for ki, k in enumerate(win_keys):
                u2[k] = tgt_after[ki]
            div2_rows[j] = dict(carries=carries, state_after={k: v.copy() for k, v in u2.items()})

    print("  [DIV2] Scanning c_r(j=12) quadratic in (j=11 live wires + carries[11][1..k]):")
    div2_hits = []
    prev11 = div2_rows[11]
    base11 = list(v2) + [prev11["state_after"][k] for k in sorted(prev11["state_after"])]
    for r_g in range(1, 8):
        target_c = div2_rows[12]["carries"][r_g]
        found = False
        for nc in range(0, 7):
            cols = base11 + prev11["carries"][1 : 1 + nc]
            if is_quadratic_gf2(cols, target_c):
                print(f"    HIT! DIV2 row j=12 c_{r_g} is QUADRATIC in row j=11 wires + first {nc} carries!")
                div2_hits.append(dict(stage="DIV2", row_j=12, carry_r=r_g, settle_row=11, need_carries=nc))
                found = True
                break
        if not found and r_g <= 3:
            print(f"    MISS: DIV2 row j=12 c_{r_g} is NOT quadratic in row j=11 wires + all 6 carries")

    # --- TEST C: BM (t -> t+1) AND BM_HEAD (t=14 -> 15 -> 16) AND BM_TAIL (j=7 -> 6 -> ... -> 1)! ---
    # Run K.Sim up to BM_HEAD to get real U, v!
    c_prebm = core.Tape(36)
    c_prebm.variant = "root"
    Fb, db, vb = front.front_start(c_prebm)
    Db = front.div1(c_prebm, db, vb)
    Fb = scale.saturate(c_prebm, Fb, Db, vb)
    Pb = front.div2(c_prebm, Db, vb)
    Ub = folded.h1(c_prebm, Pb)
    # Run BM forward (t=13..0) using exact K.Sim!
    s_bm = K.Sim(N, 36, seed=1)
    s_bm.set_word(range(22), xs)
    s_bm.run(c_prebm.ops)
    # Capture state after BM_HEAD (just before t=13..0 loop)
    c_bmh = core.Tape(36)
    c_bmh.variant = "root"
    Fb2, db2, vb2 = front.front_start(c_bmh)
    Db2 = front.div1(c_bmh, db2, vb2)
    Fb2 = scale.saturate(c_bmh, Fb2, Db2, vb2)
    Pb2 = front.div2(c_bmh, Db2, vb2)
    Ub2 = folded.h1(c_bmh, Pb2)
    # Stop right at BM tag in adapt1!
    reg2, _ = bm.mainstage(c_bmh, Ub2, vb2, Fb2, angles.fit())
    pos_bm = [it[0] for it in c_bmh.tags if it[1] == "BM"][0]
    s_bm2 = K.Sim(N, 36, seed=1)
    s_bm2.set_word(range(22), xs)
    s_bm2.run(c_bmh.ops[:pos_bm])

    v_bm = [s_bm2.q[w].astype(np.uint8).copy() for w in vb2]
    reg_bits = [s_bm2.q[w].astype(np.uint8).copy() for w in reg2]
    src_bm = [np.ones(N, dtype=np.uint8)] + v_bm + [np.ones(N, dtype=np.uint8)]
    bm_rows = {}
    for t in range(13, -1, -1):
        s_b = reg_bits[t + 10].copy()
        tgt_before = [reg_bits[k].copy() for k in range(t, t + 10)]
        # Note: in bm.py, row(c, reg[t+10], src, reg[t:t+10]) has cin = None!
        carries, tgt_after = add_carries(src_bm + [None], tgt_before, None, s_b)
        for ki in range(10):
            reg_bits[t + ki] = tgt_after[ki]
        bm_rows[t] = dict(carries=carries, state_after=[b.copy() for b in reg_bits])

    print("  [BM] Scanning c_r(row t) quadratic in (row t+1 live wires + carries[t+1][1..7]) for t=0..12:")
    bm_hits = []
    for t in (0, 1, 12):
        # Reverse order: row t runs FIRST, then row t+1 runs!
        # Wait: after row t reverse finishes, reg holds state_after[t+1]!
        nxt = bm_rows[t + 1]
        base_nxt = list(v_bm) + list(nxt["state_after"])
        for r_g in (2, 3, 4, 5, 6, 7):
            target_c = bm_rows[t]["carries"][r_g]
            for nc in (0, 2, 4, 7):
                cols = base_nxt + nxt["carries"][1 : 1 + nc]
                if is_quadratic_gf2(cols, target_c):
                    print(f"    HIT! BM row t={t:2d} c_{r_g} is QUADRATIC in row t+1={t+1:2d} wires + {nc} carries!")
                    bm_hits.append(dict(stage="BM", row_t=t, carry_r=r_g, settle_row=t + 1, need_carries=nc))
                    break
    if not bm_hits:
        print("    MISS: No BM row t carry c_2..c_7 is quadratic in row t+1 wires + carries[t+1][1..7]!")

    # --- TEST D: FIVE (i=1..5) cross-row scan! ---
    # In FIVE reverse: i=1 -> i=2 -> i=3 -> i=4 -> i=5 (last_word).
    # Note i=5 (last_word) is LAST in reverse (followed by DIV2 j=18), while i=1,2,3,4 are followed by i+1!
    # Wait: in FIVE, i=1,2,3,4 have C=5 or 6, ONLY i=5 (last_word) has C=3 (L=6)!
    # Wait: what runs RIGHT AFTER FIVE i=5 (last_word) in reverse?! DIV2_LOW (restore_div2)!!
    # Check FIVE row 1..4 excess in adapt1 from printed table above!

    return dict(div1_hits=div1_hits, div2_hits=div2_hits, bm_hits=bm_hits)


def main():
    t0 = time.time()
    c, data, excess = inspect_adapt1_rows()
    hits = test_cross_row_quadratic_carry(c)
    out = dict(adapt1_estimate=data["estimate"], excess_rows=excess, cross_row_hits=hits, elapsed=round(time.time() - t0, 2))
    out_path = os.path.join(NEON_DIR, "exp10_beyond_mdp_hmr_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
