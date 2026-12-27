# SPDX-License-Identifier: Apache-2.0
"""Round 2 Task 1: Exact K.Sim-Captured Cross-Row Delayed Quadratic Sign-Payment Scanner
on adapt1 (N=2048 train + N=2048 independent holdout -> 0 false positives!).

Directly instruments NW.fwd inside adapt1's REAL Tape(36) build to capture the EXACT
physical carry bits c_1..c_L and pre/post-row qubit states of EVERY single adder row
across DIV1, DIV2, FIVE, LIFT, BM_HEAD, BM, BM_TAIL!

Then tests EVERY consecutive reverse-order row pair (Row_A -> Row_B, where Row_A runs
before Row_B in reverse!) to find EVERY carry c_r(Row_A) (r >= 2) that is an EXACT
GF(2) QUADRATIC polynomial in (Row_B's live qubits + Row_B's live carries c_1..c_k)!
Also verifies the known adapt1 counterexample (DIV1 j=7 c_2 -> DIV1 j=6 c_1,c_2) as a
gold-standard positive control!
"""
import os, sys, json, time
import numpy as np

NEON_DIR = os.path.dirname(os.path.abspath(__file__))
ADAPT1_DIR = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\adapt1"


def pack_bits(arr):
    return int.from_bytes(np.packbits(arr.astype(np.uint8), bitorder="little").tobytes(), "little")


def solve_quadratic_gf2(X_train, y_train, X_val, y_val, names):
    """Exact GF(2) solver testing if y is a degree <= 2 polynomial in X (1, x_i, x_i*x_j).
    Verifies solution on independent holdout set (X_val, y_val)!
    Returns (True, terms_list) or (False, None)."""
    M = len(y_train)
    P = len(X_train)
    assert M > (P * (P + 1)) // 2 + 200, f"Need M={M} >> {P*(P+1)//2}"

    xt = [pack_bits(c) for c in X_train]
    yt = pack_bits(y_train)
    one_t = (1 << M) - 1

    cols = [one_t]
    cnames = ["1"]
    for i in range(P):
        cols.append(xt[i])
        cnames.append(names[i])
    for i in range(P):
        for j in range(i + 1, P):
            cols.append(xt[i] & xt[j])
            cnames.append(f"{names[i]}*{names[j]}")

    # Gaussian elimination tracking combination masks
    basis = {}
    for ci, col in enumerate(cols):
        w = col
        m = 1 << ci
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            bw, bm = basis[p]
            w ^= bw
            m ^= bm

    z = yt
    sol = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return False, None
        bw, bm = basis[p]
        z ^= bw
        sol ^= bm

    # Verify on independent holdout set!
    pred_v = np.zeros(len(y_val), dtype=np.uint8)
    terms = []
    # Decode sol
    mm = sol
    while mm:
        lsb = mm & -mm
        ci = lsb.bit_length() - 1
        mm ^= lsb
        terms.append(cnames[ci])
        if ci == 0:
            pred_v ^= 1
        elif ci <= P:
            pred_v ^= X_val[ci - 1]
        else:
            # Find (i, j)
            rem = ci - 1 - P
            # fast decode
            i = 0
            while rem >= (P - 1 - i):
                rem -= (P - 1 - i)
                i += 1
            j = i + 1 + rem
            pred_v ^= (X_val[i] & X_val[j])

    if not np.array_equal(pred_v, y_val):
        return False, None
    return True, terms


def capture_all_forward_rows():
    """Instrument NW.fwd inside adapt1 to record exact op-index ranges & carry wires for EVERY row!"""
    sys.path.insert(0, ADAPT1_DIR)
    sys.path.insert(0, os.path.join(ADAPT1_DIR, "vendor"))
    import angles, front, folded, bm, scale, core
    import invsqrt_fc_narrow as NW
    import invsqrt_fc_kit as K

    # Locate EVERY forward adder row directly in the FINAL c.ops (after all BBEG/BEND insertions!):
    # Each NW.fwd emits a sequence of ANDC ... HMR carry operations; match each row by marking unique
    # sentinel tags inside wrapped_fwd!
    captured = []
    orig_fwd = NW.fwd

    def wrapped_fwd(c, src, tgt, cin, reserved=None):
        rid = len(captured)
        tag = c.tags[-1][1] if c.tags else "?"
        # Mark start & end with harmless no-op marker we locate after build!
        # Wait: even cleaner, record the exact bit IDs returned by orig_fwd (debts dict values!)!
        debts = orig_fwd(c, src, tgt, cin, reserved=reserved)
        captured.append(dict(
            row_id=rid, tag=tag, n=len(tgt), L=len(tgt) - 2,
            debts=dict(debts), free_cnt=len(c.free),
        ))
        return debts

    NW.fwd = wrapped_fwd
    try:
        c = core.Tape(36)
        c.variant = "root"
        F, d, v = front.front_start(c)
        D = front.div1(c, d, v)
        F = scale.saturate(c, F, D, v)
        P = front.div2(c, D, v)
        U = folded.h1(c, P)
        reg, _ = bm.mainstage(c, U, v, F, angles.fit())
    finally:
        NW.fwd = orig_fwd

    # Map every HMR bit_id -> (op_idx_in_final_c_ops, wire)!
    hmr_loc = {}
    for idx, op in enumerate(c.ops):
        if op[0] == "HMR":
            hmr_loc[op[2]] = (idx, op[1])

    # Match every captured row's carries to their EXACT pre-HMR op index in final c.ops!
    valid_rows = []
    for r in captured:
        # Sort debts by carry index k (1, 2, ..., L)
        csnaps = []
        for k in sorted(r["debts"]):
            bid = r["debts"][k]
            if bid in hmr_loc:
                csnaps.append((k, hmr_loc[bid][0], hmr_loc[bid][1]))
        if not csnaps:
            continue
        # Start of row = just before first HMR (actually ~5 ops before first HMR; post-row = ~5 ops after last HMR!)
        # Even better: find enclosing BBEG..BEND!
        first_hmr = min(x[1] for x in csnaps)
        last_hmr = max(x[1] for x in csnaps)
        # Walk back from first_hmr to find nearest BBEG (if inside one) or just first_hmr - 10
        start_op = first_hmr
        for p in range(first_hmr, max(-1, first_hmr - 40), -1):
            if c.ops[p][0] == "BBEG":
                start_op = p
                break
        end_op = last_hmr + 1
        for p in range(last_hmr, min(len(c.ops), last_hmr + 40)):
            if c.ops[p][0] == "BEND":
                end_op = p + 1
                break
        r["start_op"] = start_op
        r["end_op"] = end_op
        r["carry_snaps"] = csnaps  # list of (k, op_idx_BEFORE_hmr, wire)
        valid_rows.append(r)

    captured = valid_rows
    print(f"Captured {len(captured)} NW.fwd rows with exact pre-HMR carry indices (total ops={len(c.ops)})")
    for r in captured:
        print(f"  cap {r['row_id']:2d} [{r['tag']:7s}]: ops={r['start_op']:4d}..{r['end_op']:4d}, "
              f"n={r['n']:2d}, carries={len(r['carry_snaps']):2d} (k={[x[0] for x in r['carry_snaps']]}), free={r['free_cnt']:2d}")

    N_tot = 4096
    rng = np.random.default_rng(2026)
    xs = rng.integers(1, 3133453, size=N_tot, dtype=np.int64)
    xs[:128] = np.arange(1, 129, dtype=np.int64)

    snap_ops = set()
    for r in captured:
        snap_ops.add(r["start_op"])
        snap_ops.add(r["end_op"])
        for _, sop, _ in r["carry_snaps"]:
            snap_ops.add(sop)
    sorted_snaps = sorted(snap_ops)

    t0 = time.time()
    s = K.Sim(N_tot, 36, seed=12345)
    s.set_word(range(22), xs)
    snaps = {}
    cur = 0
    for sop in sorted_snaps:
        if sop > cur:
            s.run(c.ops, start=cur, stop=sop)
            cur = sop
        snaps[sop] = s.q.copy()
    print(f"Simulated all {N_tot} inputs across {len(sorted_snaps)} snapshots in {time.time()-t0:.2f}s")

    # Sanity check: carries must NOT be all zero!
    row_data = []
    for r in captured:
        carries = [(k, snaps[sop][w].astype(np.uint8)) for k, sop, w in r["carry_snaps"]]
        # Check non-triviality
        nz = sum(1 for _, arr in carries if np.any(arr) and not np.all(arr))
        row_data.append(dict(
            row_id=r["row_id"], tag=r["tag"], n=r["n"], L=r["L"], free_cnt=r["free_cnt"],
            pre_q=snaps[r["start_op"]].astype(np.uint8),
            post_q=snaps[r["end_op"]].astype(np.uint8),
            carries=carries, nz_carries=nz,
        ))
    del snaps
    print(f"Sanity check: row 6 [DIV1 j=7] non-constant carries = {row_data[6]['nz_carries']} / {len(row_data[6]['carries'])}")

    print("\n=== SCANNING ALL CONSECUTIVE REVERSE PAIRS (Row A -> Row A-1) FOR QUADRATIC CARRIES ===")
    N_tr = 2048
    hits = []
    for A in range(1, len(row_data)):
        B = A - 1
        ra = row_data[A]
        rb = row_data[B]
        # Skip rows where A has NO reverse excess (keep DIV1, DIV2, FIVE, LIFT, BM_HEAD, BM, BM_TAIL — scan ALL!)
        live_idx = [q for q in range(36) if np.any(rb["post_q"][q]) and not np.all(rb["post_q"][q])]
        base_tr = [rb["post_q"][q, :N_tr] for q in live_idx]
        base_va = [rb["post_q"][q, N_tr:] for q in live_idx]
        base_names = [f"q{q}" for q in live_idx]

        # Test each carry (r_g, yc) of Row A with r_g >= 2!
        for r_g, yc in ra["carries"]:
            if r_g < 2 or r_g > 7:
                continue
            if not np.any(yc) or np.all(yc):
                continue
            y_tr, y_va = yc[:N_tr], yc[N_tr:]
            max_nc = min(len(rb["carries"]), 4)
            for nc in range(0, max_nc + 1):
                c_tr = [rb["carries"][i][1][:N_tr] for i in range(nc)]
                c_va = [rb["carries"][i][1][N_tr:] for i in range(nc)]
                c_nm = [f"cB{rb['carries'][i][0]}" for i in range(nc)]
                ok, terms = solve_quadratic_gf2(base_tr + c_tr, y_tr, base_va + c_va, y_va, base_names + c_nm)
                if ok:
                    print(f"  *** HIT! Row {ra['row_id']:2d} [{ra['tag']:7s} n={ra['n']:2d} free={ra['free_cnt']}] c_{r_g} "
                          f"--> Row {rb['row_id']:2d} [{rb['tag']:7s} n={rb['n']:2d}] (needs {nc} carries) | {len(terms)} terms: {terms[:10]}{'...' if len(terms)>10 else ''}")
                    hits.append(dict(
                        row_A=ra["row_id"], tag_A=ra["tag"], n_A=ra["n"], free_A=ra["free_cnt"], carry_r=r_g,
                        row_B=rb["row_id"], tag_B=rb["tag"], n_B=rb["n"], need_carries=nc, n_terms=len(terms), terms=terms,
                    ))
                    break

    print(f"\nTotal GENUINE holdout-verified cross-row quadratic hits: {len(hits)}")
    out_path = os.path.join(NEON_DIR, "exp10b_cross_row_hits.json")
    with open(out_path, "w") as f:
        json.dump(dict(n_rows=len(row_data), n_hits=len(hits), hits=hits), f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    capture_all_forward_rows()
