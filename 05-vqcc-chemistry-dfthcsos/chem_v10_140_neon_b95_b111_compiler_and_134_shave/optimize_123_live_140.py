# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Deliverable 2B: Full 15-Batch Live Optimization of
#123 `three_fit2.npz` (15/95/29, A=1,501, currently 4,156 CCX = 267.32M in #139)
AND #123 `margin_fit1.npz` (15/95/29, A=1,501, 19.08/19.27 mHa)!

Runs our full T-hyperplane + g0-trim + Zero-Stall 3|8 + CCZ_IF + Joint GL(11,2) + engine47_140
optimizer across ALL 15 REAL batches of BOTH files at 0.000 mHa chemistry change, and verifies
BOTH complete 15-loader families via unmodified official `recover_words_from_circuits` at
64 shots/address in BOTH directions (Q <= 128, 0 errors, 0 Z_POW)!
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from guard140 import (
    INP_123_MARGIN,
    INP_123_THREE,
    WORK_DIR,
    peak_rss_bytes,
    safe_dump_json,
    setup_apache_paths,
    sha256_file,
)

setup_apache_paths()
from dfthcsos import verify as official_verify
from engine38_140 import compile_38_140
from engine38_zerostall_140 import compile_38_zerostall
from engine47_140 import compile_47_140
from t_hyperplane_140 import contract_general, detect_invariant_controls, sample_joint_gl11_b95
from verify140 import verify_family_64shot, verify_single_kmb


def compile_batch_1501_best(prev: np.ndarray, nxt: np.ndarray, k: int, seed: int, deep: bool = True):
    A = len(prev)
    delta = (prev ^ nxt).astype(np.uint8)
    _, fan, _, _, act = contract_general(delta, low_bits=4)
    det = detect_invariant_controls(prev, nxt, low_bits=4)
    m, L = len(fan), len(act)
    cands = []

    if m == 30 and L == 15:
        rng = np.random.default_rng(seed + 1501 + 97 * k)
        n_sh = 3 if deep else 2
        shears = [(None, 0)] + [sample_joint_gl11_b95(A, 3, rng, allow_high_perm=True) for _ in range(n_sh)]

        # 1) Race engine38_140 (g0-trim + T-hyperplane + Joint GL(11,2) + CCZ_IF!)
        for si, (M, c) in enumerate(shears):
            g0_list = (None, 6) if (si == 0 and deep) else (None,)
            for g0c in g0_list:
                try:
                    raw, meta, vm = compile_38_140(
                        prev, nxt, mode="sign", use_t_hyperplane=True,
                        g0_cap=g0c, iq=22, nanchor=5, cap=22, speed=8.0,
                        seed=seed + 31 * si + 7 * k, nseeds_plane=16 if si == 0 else 12,
                        use_beam_dt18=False, gl11_M=M, gl11_c=c,
                    )
                    meta["gl11_idx"] = si
                    cands.append((meta["expected_one_way"], raw, meta, vm))
                    if meta["expected_one_way"] <= 283.0:
                        break
                except Exception:
                    continue
            if cands and min(t[0] for t in cands) <= 283.0:
                break

        # 2) Also race Zero-Stall 3|8 on identity when deep and best > 283.5
        if deep and (not cands or min(t[0] for t in cands) > 283.5):
            try:
                raw, meta, vm = compile_38_zerostall(
                    prev, nxt, mode="sign", use_t_hyperplane=True,
                    n_pref_lock=12, n_keep_anc=4, seed=seed + 11 * k,
                    nseeds_plane=8, use_beam_dt18=False,
                )
                meta["gl11_idx"] = 0
                cands.append((meta["expected_one_way"], raw, meta, vm))
            except Exception:
                pass
    else:
        # Follower batch (e.g. B10 m=20, B12 m=20, B14 m=18 on three_fit2.npz!)
        raw, meta, vm = compile_47_140(
            prev, nxt, mode="auto", use_t_hyperplane=True, use_planted_high=True,
            n_gl11=4 if deep else 2, n_subspaces=40 if deep else 32, seed=seed + 17 * k,
        )
        cands.append((meta["expected_one_way"], raw, meta, vm))

    assert cands, f"No compiler succeeded on B{k} (m={m}, L={L})"
    cands.sort(key=lambda t: t[0])
    return cands[0][1], cands[0][2], cands[0][3], dict(m=m, L=L, zc=det["is_zero_carrier"], n_ph=len(det["planted_high_masks"]))


def optimize_npz(name: str, npz_path: Path, lam_eff: float, baseline_ccx: float | None, deep: bool = True):
    t0 = time.monotonic()
    out_dir = WORK_DIR / f"kmb_123_{name}"
    out_dir.mkdir(exist_ok=True)
    with np.load(npz_path, allow_pickle=False) as z:
        words = z["angle_words"].astype(np.uint8)
        W = z["W"]
        edges = z["tree_edges"]
    A, n_ang = words.shape
    R, B, C = W.shape
    print(f"\n================ LIVE OPTIMIZING #123 {name} (A={A}, {R}/{B}/{C}) ================", flush=True)

    kmbs = []
    recs = []
    for k in range(15):
        prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else words[:, 5 * (k - 1) : 5 * k]
        nxt = words[:, 5 * k : 5 * (k + 1)]
        tk = time.monotonic()
        raw, meta, vm, info = compile_batch_1501_best(prev, nxt, k, seed=1400 + 53 * k, deep=deep)
        kmb_file = out_dir / f"angle_k_{k}.kmb"
        kmb_file.write_bytes(raw)
        kmbs.append(raw)
        v = verify_single_kmb(raw, prev, nxt, mode=vm, salt=f"140-{name}-B{k}", repeats=16)
        assert v["verified"] and v["qubits"] <= 128 and v["z_pow"] == 0
        print(
            f"  B{k:2d} (m={info['m']:2d} L={info['L']:2d}): exp={meta['expected_one_way']:5.1f} "
            f"(ccx={v['ccx']}, ccz={v['ccz_if']}, eng={meta['engine']}, T={int(meta.get('t_hyperplane', False))}, "
            f"gl={meta.get('gl11_idx', 0)}, comp={meta['components']}) "
            f"obs={v['observed_mean_one_way']:.5f} mut={v['mutations_rejected']} {time.monotonic()-tk:.1f}s rss={v['peak_rss_mb']}MB",
            flush=True,
        )
        recs.append(dict(k=k, kmb=kmb_file.name, mode=vm, structure=info, meta=meta, verify=v))

    # Full 15-batch 64-shot official family verification!
    te_tmp = out_dir / "tree_edges.npy"
    np.save(te_tmp, edges)
    fam = verify_family_64shot(
        kmbs, words, j=5, salt_prefix=f"140-{name}-FAM", repeats=16, sub_npz=npz_path, tree_edges=te_tmp
    )
    total_ccx = float(fam["expected_one_way_pass"])
    hc = official_verify.heuristic_costs(num_orbitals=76, rank_r=R, bases_b=B, ensemble_c=C, brot=7)
    ns = (A - 1).bit_length()
    Q = hc["persistent_qubits"] + 35 + max(hc["temporary_qubits"], fam["max_qubits"] - (ns + 35))
    T_nl = hc["toffoli"]
    T_tot = T_nl + 2.0 * total_ccx
    score = lam_eff * Q * T_tot
    base_score = (lam_eff * Q * (T_nl + 2.0 * baseline_ccx)) if baseline_ccx is not None else None
    print(
        f">>> [VERIFIED 15-BATCH {name}] PASS={total_ccx:.1f} CCX (obs={fam['observed_mean_one_way_pass']:.5f}, "
        f"ccz={fam['total_ccz_if']}, Q_loader={fam['max_qubits']}, 0 errs) -> "
        f"PROJECTED SCORE = {score:,.2f} (lam={lam_eff:.6f}, Q={Q}, T_nl={T_nl})"
        + (f" | SHAVED {total_ccx - baseline_ccx:+.1f} CCX ({score - base_score:+,.2f} pts vs {baseline_ccx:.1f}!)" if baseline_ccx else "")
        + f" rss={fam['peak_rss_mb']}MB [{time.monotonic()-t0:.1f}s]",
        flush=True,
    )
    return dict(
        name=name,
        input=str(npz_path),
        input_sha256=sha256_file(npz_path),
        shape=f"{R}/{B}/{C}",
        A=A,
        Q=int(Q),
        T_nl=int(T_nl),
        lambda_eff=lam_eff,
        baseline_ccx_pass=baseline_ccx,
        new_ccx_pass=total_ccx,
        shaved_ccx=round(total_ccx - baseline_ccx, 2) if baseline_ccx is not None else None,
        projected_score=round(score, 2),
        baseline_score=round(base_score, 2) if base_score is not None else None,
        per_batch=recs,
        family_verify=fam,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["three_fit2", "margin_fit1", "both"], default="both")
    args = ap.parse_args()
    if args.target in ("three_fit2", "both"):
        r3 = optimize_npz("three_fit2", INP_123_THREE, lam_eff=46.935893878, baseline_ccx=4156.0, deep=True)
        safe_dump_json(WORK_DIR / "optimize_123_three_fit2.json", r3)
    if args.target in ("margin_fit1", "both"):
        rm = optimize_npz("margin_fit1", INP_123_MARGIN, lam_eff=46.941785655, baseline_ccx=None, deep=False)
        safe_dump_json(WORK_DIR / "optimize_123_margin_fit1.json", rm)


if __name__ == "__main__":
    main()
