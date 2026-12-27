"""Driver for exact C++ pi_onebody_sa + dfthc_refit certification.
Tests BOTH:
  1. guarded.npz (all 65 existing relations) -> measure exact e1 & lambda_eff reduction!
  2. super_pareto_r384.npz (slot 13 r=23->22), exact_pareto_r384.npz (slot 8 r=24->23),
     super_pareto_r383.npz (slots 9 & 13 r=23->22) -> drop e1 < 19.5 mHa & certify ALL 4 GATES!
"""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
ASTRA = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_8_127_50")
VDIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
REFIT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\tools\dfthc-refit")
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REFIT_DIR))

import chem
import coded_qat_gpu as cq
import refit_pareto_tables as rpt
import dfthc_refit as dr

g = np.load(ASTRA / "guarded.npz")
ref = dict(np.load(ASTRA / "reference.npz"))
edges = g["tree_edges"].astype(np.int64)
W0 = g["W"].astype(np.float64)
o0 = g["H2_I"].astype(np.float64) - W0.sum(1)
w_guard = g["angle_words"].astype(np.int64)
p_gauge_guard = ((w_guard >> 6) ^ ((w_guard >> 5) & 1)).astype(np.uint8)


def extract_delta_relations(w_u7):
    """Discover ALL GF(2) linear relations satisfied on rows 0..1218 by delta_k (bits 0..4,5? No, bits 0..5 = low 6 bits,
    specifically any GF(2) linear combination of the 30 low bits [0..5] of delta_k that equals a separable function
    of the 11 address bits — i.e., exact relation basis for rank_47!).
    Wait: simpler & exact — extract all b0, b1, b2 GF(2) masks on delta_k whose truth table is in Cache().S!
    """
    sys.path.insert(0, str(WORK / "src"))
    from synth import Cache, wordcols, basis, bits
    cache = Cache()
    rels = []  # list of (slot k, mask35, rhs_vec_76)
    for k in range(15):
        dk = (w_u7[:, 5*k:5*k+5] ^ (w_u7[:, 5*k-5:5*k] if k else 0)).astype(np.int64)
        # Check rank of bits 0..5 (30 cols) + bit 6 (5 cols) modulo Cache().S
        # Wait: bit 6 ^ bit 5 is ALREADY locked by fixed_p!
        # Find exact kernel of the 30 non-sign columns [b in 0..5] mod cache.S!
        cols = []
        col_bitpos = []
        for s in range(5):
            for b in range(6):
                cols.append(int.from_bytes(np.packbits((dk[:, s] >> b) & 1, bitorder="little").tobytes(), "little"))
                col_bitpos.append(7 * s + b)
        # Build S = cache.S.copy() and find every linear combination of cols in cache.S!
        S = cache.S.copy()
        from group import add
        for idx, cval in enumerate(cols):
            # Track combination of cols in upper bits (offset 130)
            res = add(S, cval, 1 << (130 + idx))
            if res is not None:
                comb = res >> 130
                mask35 = 0
                for j in bits(comb):
                    mask35 |= 1 << col_bitpos[j]
                # Compute exact required parity bit on rows 0..75 from current w_u7!
                # Wait: since the relation holds across ALL 1219 rows (its XOR equals a fixed function of address!),
                # keeping its parity EQUAL to its current value on rows 0..75 GUARANTEES it stays in cache.S!
                rhs76 = np.zeros(76, dtype=np.uint8)
                for row in range(76):
                    d_pack = 0
                    for s in range(5):
                        d_pack |= int(dk[row, s] & 127) << (7 * s)
                    rhs76[row] = (d_pack & mask35).bit_count() & 1
                rels.append((k, mask35, rhs76))
    return rels


def run_sa_on_table(name, w_u7, W, o, sweeps=8000, t0=5e-6, t1=1e-10, seed=1):
    """Run C++ pi_onebody_sa on rows 0..75 of w_u7 at (W, o), preserving ALL exact delta relations & p_gauge!"""
    w_u7 = w_u7.astype(np.int64).copy()
    p_gauge = ((w_u7 >> 6) ^ ((w_u7 >> 5) & 1)).astype(np.uint8)
    rels = extract_delta_relations(w_u7)
    r_before = cq.verify_delta_ranks(w_u7)

    u2 = chem.decode((w_u7[76:] * chem.step).reshape(9, 127, 75), edges)
    X = chem.factors(u2, W)
    h1p = ref["h"] - chem.square(o.ravel() @ X)
    ev, Q = np.linalg.eigh(h1p)
    u1 = chem.decode((w_u7[:76] * chem.step), edges)
    aa, bb = linear_sum_assignment(-np.abs(u1 @ Q))
    # Permute ev & Q rows so row j of vec corresponds to row j of w_u7!
    lam_row = np.empty(76, dtype=np.float64)
    vec_row = np.empty((76, 76), dtype=np.float64)
    for a_i, b_i in zip(aa, bb):
        lam_row[a_i] = ev[b_i]
        vec_row[a_i] = Q[:, b_i]

    sa_dir = WORK / f"_sa_{name}"
    sa_dir.mkdir(exist_ok=True)
    np.ascontiguousarray(h1p, dtype="<f8").tofile(sa_dir / "H.f64")
    np.ascontiguousarray(lam_row, dtype="<f8").tofile(sa_dir / "lam.f64")
    np.ascontiguousarray(vec_row, dtype="<f8").tofile(sa_dir / "vec.f64")
    np.ascontiguousarray(edges, dtype="<i8").tofile(sa_dir / "tree.i64")
    np.ascontiguousarray(w_u7[:76], dtype="u1").tofile(sa_dir / "words_u8.bin")
    np.ascontiguousarray(p_gauge[:76], dtype="u1").tofile(sa_dir / "fixed_p.u8")

    rels_arr = [len(rels)]
    rhs_list = []
    for k, mask35, rhs76 in rels:
        rels_arr.extend([k, mask35])
        rhs_list.append(rhs76)
    np.ascontiguousarray(rels_arr, dtype="<i8").tofile(sa_dir / "rels.i64")
    if rhs_list:
        np.ascontiguousarray(np.concatenate(rhs_list), dtype="u1").tofile(sa_dir / "rel_rhs.u8")
    else:
        (sa_dir / "rel_rhs.u8").write_bytes(b"")

    win_bin = WORK / "win_bin/pi_onebody_sa.exe"
    if win_bin.exists():
        env = os.environ.copy()
        env["PATH"] = r"C:\Strawberry\c\bin;" + env.get("PATH", "")
        cmd = [str(win_bin), str(sa_dir), "--sweeps", str(sweeps), "--t0", str(t0), "--t1", str(t1), "--seed", str(seed)]
    else:
        env = None
        wsl_dir = "/mnt/d/" + str(sa_dir)[3:].replace("\\", "/")
        wsl_bin = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_qromplan_sub243m/bin/pi_onebody_sa"
        cmd = ["wsl", wsl_bin, wsl_dir, "--sweeps", str(sweeps), "--t0", str(t0), "--t1", str(t1), "--seed", str(seed)]
    t_s = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    dt = time.time() - t_s
    info = json.loads(p.stdout.strip().splitlines()[-1])
    w_best1 = np.fromfile(sa_dir / "words_best_u8.bin", dtype="u1").reshape(76, 75).astype(np.int64)
    w_out = w_u7.copy()
    w_out[:76] = w_best1
    r_after = cq.verify_delta_ranks(w_out)
    assert r_after == r_before, f"Rank changed! {r_before} -> {r_after}"
    print(f"  [SA {name}] {dt:.1f}s ({len(rels)} rels, sum_r={sum(r_after)}): e1 {info['error_1_start']*1e3:.4f} -> {info['error_1_best']*1e3:.4f} mHa (acc={info['accepted']}/{info['proposed']})", flush=True)
    return w_out, info


def certify_with_refit(name, w_u7, W_init=W0, H2_init=None, max_evals=250):
    if H2_init is None:
        H2_init = g["H2_I"].astype(np.float64)
    tmp_npz = WORK / f"_cert_sa_{name}.npz"
    np.savez(tmp_npz, H1_I=g["H1_I"], H2_I=H2_init, Hsym_lower=g["Hsym_lower"],
             U=chem.decode((w_u7[76:] * chem.step).reshape(9, 127, 75), edges),
             W=W_init, angle_words=w_u7, tree_edges=edges)
    P = dr.femoco_problem(tmp_npz, w_u7, 7, VDIR)
    m0 = P.official(P.y0())
    print(f"  [{name}] pre-refit: e1={m0['error_1']*1e3:.4f} e2={m0['error_2']*1e3:.4f} gap={m0['E_gap']:.6f} leff={m0['lambda_eff']:.6f} PASS={P.passes(m0)}", flush=True)
    e1_tgt = None if m0["error_1"] * 1e3 <= 19.995 else 19.995
    t0 = time.time()
    res = dr.refit(P, P.y0(), (e1_tgt, 19.998, 3.914908), max_evals=max_evals)
    if res["y"] is None:
        print(f"  [{name}] refit failed: stop={res['stop']} ({time.time()-t0:.1f}s)", flush=True)
        return None, m0
    m1 = P.official(res["y"])
    w_opt, wB_opt = P.split(res["y"])
    # Jacobi gauge polish
    from rotate import jacobi
    x_cat = np.concatenate((w_opt, wB_opt[:, None, :]), axis=1)
    y_cat = jacobi(x_cat, nround=10)
    w_rot, wB_rot = y_cat[:, :-1], y_cat[:, -1]
    m2 = P.official(P.from_weights(w_rot, wB_rot))
    if P.passes(m2) and m2["lambda_eff"] < m1["lambda_eff"]:
        w_opt, wB_opt, m1 = w_rot, wB_rot, m2
    r_now = cq.verify_delta_ranks(w_u7)
    print(f"  [{name}] POST-REFIT ({time.time()-t0:.1f}s): PASS={P.passes(m1)} sum_r={sum(r_now)} | e1={m1['error_1']*1e3:.4f} e2={m1['error_2']*1e3:.4f} gap={m1['E_gap']:.6f} leff={m1['lambda_eff']:.6f}", flush=True)
    if P.passes(m1):
        out_p = WORK / f"PASS_SA_{name}.npz"
        np.savez(out_p, H1_I=g["H1_I"], H2_I=wB_opt, Hsym_lower=g["Hsym_lower"],
                 U=chem.decode((w_u7[76:] * chem.step).reshape(9, 127, 75), edges),
                 W=w_opt, angle_words=w_u7, tree_edges=edges)
        print(f"  >>> SAVED {out_p.name} <<<", flush=True)
    return (w_opt, wB_opt), m1


def main():
    # 1. Test guarded.npz first (all 65 existing relations) -> check lambda_eff drop!
    print("\n=== TEST 1: guarded.npz (r=385, 65 existing rels) ===", flush=True)
    w_g_sa, _ = run_sa_on_table("guarded_r385", w_guard, W0, o0, sweeps=6000, t0=3e-6, t1=1e-10, seed=11)
    certify_with_refit("guarded_r385", w_g_sa)

    # 2. Test super_pareto_r384.npz (slot 13 r=23->22), exact_pareto_r384.npz (slot 8 r=24->23), super_pareto_r383.npz (slots 9,13 -> 22)
    for tag, fname in [
        ("super_r384", "super_pareto_r384.npz"),
        ("exact_r384", "exact_pareto_r384.npz"),
        ("super_r383", "super_pareto_r383.npz"),
    ]:
        fp = WORK / fname
        if not fp.exists():
            continue
        print(f"\n=== TEST: {tag} ({fname}) ===", flush=True)
        d = dict(np.load(fp))
        w = rpt.repair_onebody_for_new_b2(d["angle_words"].astype(np.int64))
        w_sa, _ = run_sa_on_table(tag, w, W0, o0, sweeps=10000, t0=8e-6, t1=1e-10, seed=17)
        res, m = certify_with_refit(tag, w_sa)
        # If e1 still slightly > 20 mHa, try a second round of SA!
        if res is None and m["error_1"] * 1e3 > 20.0:
            w_sa2, _ = run_sa_on_table(tag + "_r2", w_sa, W0, o0, sweeps=15000, t0=3e-6, t1=1e-11, seed=29)
            certify_with_refit(tag + "_r2", w_sa2)


if __name__ == "__main__":
    main()
