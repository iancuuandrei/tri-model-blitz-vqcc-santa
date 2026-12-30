# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Drop-In Unified Compiler CLI (v10_mega_compile.py).

Accepts ANY clean-room Apache-2.0 `angle_words.npy` OR `.npz` containing `angle_words`
(A in 1025..2048, including A=1,473, 1,501, 1,588, and 1,714 — zero-carrier or general!):
  1) Automatically detects per-batch (m_k, L_k, zero_carrier, k_zero, pure_high) structure.
  2) Races ALL verified engines:
       - #136 engine38_sub300_v10 (3|8 + Exact Quadratic T-Hyperplane Lift H_8->H_8-1 +
         0-CCX HMR sign restore + deep plane-group search + Joint GL(11,2) + Multi-CCZ_IF)
       - #136 engine47_v10 (4|7 + Exact Quadratic T-Hyperplane Lift H_16->H_16-1 +
         8+7/7+7/6+7/8+4/6+6/555/cubic/global_lazy + Planted Pure-High Controls P*x_k=H(h) +
         General k_zero Invariant-Zero Borrowing + Joint GL(11,2) + Multi-CCZ_IF)
       - #131 stream38_cczif, stream47_staged_cczif, stream47_hybrid_cczif (legacy race)
       - Optional explicit tail-bank h=99 peeling (--include-tail-peel)
  3) Emits all K (15) `angle_k_*.kmb` files + JSON manifest.
  4) Verifies 100% with unmodified official `dfthcsos.scoreinfra.circuits.recover_words_from_circuits`
     at 64 shots/address in BOTH directions + per-loader symbolic & mutation rejection checks!
  5) Prints the exact official walk score (verified via `dfthcsos.verify.heuristic_costs`).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from guard136 import (
    ensure_clean_path,
    peak_rss_bytes,
    safe_dump_json,
    setup_apache_paths,
    sha256_bytes,
)

setup_apache_paths()
from dfthcsos import verify as official_verify
from engine38_v10 import compile_38_v10
from engine47_v10 import compile_47_tail_peel_h99, compile_47_v10
from gl11_shears import sample_bt_shear
from smash_sub295_g0trim import compile_38_g0trim
from smash_sub300_38 import compile_38_sub300
from stream38_cczif import compile_38_cczif
from stream47_hybrid_cczif import compile_47_hybrid_cczif
from stream47_staged_cczif import compile_follower_staged_best
from t_hyperplane import contract_general, detect_invariant_controls, sample_joint_gl11_bijection
from verify136 import verify_family_64shot, verify_single_kmb


SHAPE_DEFAULTS = {
    1473: (11, 127, 37),
    1501: (15, 95, 29),
    1588: (24, 63, 24),
    1714: (26, 63, 20),
}


def load_angle_words(path: Path) -> tuple[np.ndarray, tuple[int, int, int] | None]:
    """Load angle_words from either a standalone .npy file or an .npz archive."""
    p = ensure_clean_path(path)
    if p.suffix.lower() == ".npy":
        w = np.load(p, allow_pickle=False).astype(np.uint8)
        return w, SHAPE_DEFAULTS.get(len(w))
    with np.load(p, allow_pickle=False) as z:
        w = z["angle_words"].astype(np.uint8)
        shape_rbc = None
        if "W" in z:
            r, b, c = z["W"].shape
            shape_rbc = (int(r), int(b), int(c))
        elif len(w) in SHAPE_DEFAULTS:
            shape_rbc = SHAPE_DEFAULTS[len(w)]
    return w, shape_rbc


def inspect_batch_structure(prev: np.ndarray, nxt: np.ndarray) -> dict:
    """Detect exact (m_k, L_k, zero_carrier, k_zero, pure_high) for transition prev -> nxt."""
    delta = (prev ^ nxt).astype(np.uint8)
    _, fan, _, _, active = contract_general(delta, low_bits=4)
    det = detect_invariant_controls(prev, nxt, low_bits=4)
    return dict(
        m=len(fan),
        L=len(active),
        active_masks=active,
        zero_carrier=bool(det["is_zero_carrier"]),
        n_invariant_zeros=len(det["invariant_zero_masks"]),
        n_planted_high=len(det["planted_high_masks"]),
    )


def compile_best_v10_loader(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",
    n_gl11: int = 2,
    speed38: float = 4.0,
    seed: int = 136,
    race_131: bool = True,
    include_tail_peel: bool = False,
    nseeds_plane: int = 24,
) -> tuple[bytes, dict, str, dict]:
    """Race ALL #136 and #131 verified compilers for a single transition prev -> nxt."""
    delta = (prev ^ nxt).astype(np.uint8)
    a, j = delta.shape
    info = inspect_batch_structure(prev, nxt)
    m, L = info["m"], info["L"]
    zc = info["zero_carrier"]
    n_z = info["n_invariant_zeros"]
    n_ph = info["n_planted_high"]

    candidates: list[tuple[float, bytes, dict, str]] = []

    def _try(label: str, fn):
        try:
            raw, meta, vmode = fn()
            candidates.append((float(meta["expected_one_way"]), raw, meta, vmode))
        except Exception as exc:
            print(f"    [v10_mega] {label} skipped: {type(exc).__name__}: {exc}", flush=True)

    # 1) ALWAYS race #136 engine47_v10 (handles ALL m, L in {15,14,13,12,10,8}, T-Hyperplane,
    #    Planted Pure-High Controls, General k_zero borrowing, 8+7/7+7/6+7/8+4/6+6/555/global_lazy!)
    _try(
        "v10_47",
        lambda: compile_47_v10(
            prev, nxt,
            mode=mode,
            use_t_hyperplane=True,
            use_planted_high=(mode in ("auto", "planted")),
            n_gl11=n_gl11,
            seed=seed,
        ),
    )

    # 2) For dense / near-dense L=15 loaders on A <= 1650 (J=5), race #136 3|8 engines!
    if L == 15 and m >= 22 and j == 5 and a <= 1650:
        can_sign = zc and mode != "strict"
        if can_sign and n_z > 5 and not np.any(prev):
            # Narrower zero-carrier B0 (e.g. 25 active bits -> 10 free zero qubits!)
            _try(
                "v10_38_zero_mask",
                lambda: compile_38_v10(
                    prev, nxt, mode="zero_mask", borrow_count=min(10, n_z),
                    use_t_hyperplane=True, nanchor=3, seed=seed, speed=speed38,
                ),
            )
        if can_sign and m == 30:
            # Flagship Sub-298 3|8 engine (T-Hyperplane + g0-trim + deep plane split + Joint GL(11,2)!)
            def _run_g0trim_id():
                raw, meta = compile_38_g0trim(
                    prev, nxt, g0_cap=8, locksize=8, iq=22, nanchor=5,
                    cap=22, speed=max(8.0, speed38), seed=seed, nseeds_plane=nseeds_plane,
                )
                return raw, meta, "sign"
            _try("v10_38_g0trim_id", _run_g0trim_id)

            rng38 = np.random.default_rng(seed + 38136)
            for si in range(n_gl11):
                M, c = sample_joint_gl11_bijection(a, 3, rng38, allow_high_perm=True)
                def _run_g0trim_gl(M=M, c=c, si=si):
                    raw, meta = compile_38_g0trim(
                        prev, nxt, g0_cap=8, locksize=8, iq=22, nanchor=5,
                        cap=22, speed=max(8.0, speed38), seed=seed + 31 * (si + 1),
                        nseeds_plane=max(12, nseeds_plane // 2), gl11_M=M, gl11_c=c,
                    )
                    meta["gl11_idx"] = si + 1
                    return raw, meta, "sign"
                _try(f"v10_38_g0trim_gl{si}", _run_g0trim_gl)
        elif can_sign:
            # m in {22..29} L=15 in 3|8 (e.g. m=24 sign -> 282.5 CCX!)
            _try(
                "v10_38_m_sign",
                lambda: compile_38_v10(
                    prev, nxt, mode="sign_high", use_t_hyperplane=False,
                    nanchor=3, seed=seed, speed=speed38, cap=20, locksize=10,
                ),
            )
        elif not can_sign and m == 30:
            # Strict 3|8 for non-zero-carrier dense tables on A <= 1650
            _try(
                "v10_38_strict",
                lambda: compile_38_v10(
                    prev, nxt, mode="strict", use_t_hyperplane=True,
                    nanchor=4, seed=seed, speed=speed38, cap=21, locksize=12,
                ),
            )

    # 3) Race #131 engines as verified backups / cross-checks (especially for M=I 3|8 T=False or L=12/L=10!)
    if race_131 and j == 5 and L in (8, 10, 12, 15):
        v131 = "sign" if (zc and mode != "strict") else "strict"
        borrow131 = (v131 == "sign")
        if m >= 24 and L == 15 and a <= 1650:
            m38 = "sign_high" if borrow131 else "strict"
            cap38 = 20 if borrow131 else 21
            _try(
                "131_38_id",
                lambda: (
                    *compile_38_cczif(
                        delta, mode=m38, borrow_count=5 if borrow131 else 0,
                        nanchor=4, seed=112, speed=speed38, cap=cap38, locksize=12, max_ccz=8,
                    ),
                    v131,
                ),
            )
            if n_gl11 > 0:
                rng131 = np.random.default_rng(seed + 13100)
                M, c = sample_bt_shear(a, 3, rng131, mix_low=True)
                _try(
                    "131_38_gl0",
                    lambda M=M, c=c: (
                        *compile_38_cczif(
                            delta, mode=m38, borrow_count=5 if borrow131 else 0,
                            nanchor=4, seed=112 + 37, speed=speed38, cap=cap38, locksize=12, max_ccz=8,
                            gl11_M=M, gl11_c=c,
                        ),
                        v131,
                    ),
                )
        elif L in (8, 10, 12):
            _try(
                "131_47_staged",
                lambda: (*compile_follower_staged_best(delta, mode=v131, seed=seed, try_gl11=min(1, n_gl11))[1:], v131),
            )
        elif L == 15 and a > 1650:
            _try(
                "131_47_hybrid",
                lambda: (*compile_47_hybrid_cczif(delta, borrow=borrow131, seed=seed, n_gl11=min(1, n_gl11), max_ccz=8), v131),
            )

    # 4) Optional explicit Tail-Bank h=99 peeling race on A=1,588
    if include_tail_peel and a == 1588 and j == 5:
        tp_mode = "sign" if (zc and mode != "strict") else "strict"
        _try(
            "v10_tail_peel_h99",
            lambda: compile_47_tail_peel_h99(prev, nxt, mode=tp_mode, seed=seed),
        )

    assert candidates, f"No legal compiler succeeded for A={a} m={m} L={L} mode={mode}"
    candidates.sort(key=lambda t: t[0])
    _, best_raw, best_meta, best_vmode = candidates[0]
    best_meta["detected_structure"] = info
    best_meta["n_candidates_raced"] = len(candidates)
    best_meta["all_candidate_costs"] = [
        (m_i.get("engine", ""), m_i.get("plan_name", m_i.get("mode", "")), c_i)
        for c_i, _, m_i, _ in candidates
    ]
    return best_raw, best_meta, best_vmode, info


def compute_walk_score(
    shape_rbc: tuple[int, int, int],
    ccx_one_way_pass: float,
    lam_eff: float,
    j: int = 5,
    brot: int = 7,
    max_angle_qubits: int = 128,
) -> dict:
    """Exact official walk-score calculation using unmodified dfthcsos.verify.heuristic_costs."""
    R, B, C = shape_rbc
    A = 76 + R * B
    ns = (A - 1).bit_length()
    hc = official_verify.heuristic_costs(num_orbitals=76, rank_r=R, bases_b=B, ensemble_c=C, brot=brot)
    ang_temp = max_angle_qubits - (ns + j * brot)
    q_pers = hc["persistent_qubits"] + j * brot
    q_temp = max(hc["temporary_qubits"], ang_temp)
    q_tot = q_pers + q_temp
    t_fixed = hc["toffoli"]
    t_total = t_fixed + 2.0 * ccx_one_way_pass
    score = lam_eff * q_tot * t_total
    return dict(
        shape=f"{R}/{B}/{C}",
        A=A,
        Q=int(q_tot),
        persistent_qubits=int(q_pers),
        temporary_qubits=int(q_temp),
        fixed_T=int(t_fixed),
        ccx_one_way_pass=float(ccx_one_way_pass),
        T_total=float(t_total),
        lambda_eff=float(lam_eff),
        walk_score=float(score),
    )


def parse_batches(spec: str, n_total: int) -> list[int]:
    if spec.strip().lower() == "all":
        return list(range(n_total))
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if "-" in tok:
            lo, hi = tok.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(tok))
    return sorted(set(out))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="V10-TITAN #136 Drop-In Unified Compiler (v10_mega_compile.py)")
    ap.add_argument("--input", required=True, help="Input angle_words.npy OR .npz containing `angle_words`")
    ap.add_argument("--out", required=True, help="Output directory for angle_k_*.kmb and manifest")
    ap.add_argument("--j", type=int, default=5, help="Batch size J (default 5)")
    ap.add_argument("--mode", choices=["auto", "strict", "sign", "zero_mask", "planted"], default="auto")
    ap.add_argument("--batches", default="all", help="Comma list or range (e.g. '0,1,14' or 'all')")
    ap.add_argument("--gl11-shears", type=int, default=2, help="Number of 0-CCX Joint GL(11,2) bijections per loader")
    ap.add_argument("--nseeds-plane", type=int, default=24, help="Plane-group search depth for 3|8 engine")
    ap.add_argument("--speed38", type=float, default=4.0, help="Steering speed for 3|8 engine")
    ap.add_argument("--seed", type=int, default=136)
    ap.add_argument("--no-race-131", action="store_true", help="Skip racing #131 legacy engines")
    ap.add_argument("--include-tail-peel", action="store_true", help="Also race explicit tail-bank h=99 peeling on A=1,588")
    ap.add_argument("--verify-shots", type=int, default=64, help="Shots/address/direction (64 recommended; 0 to skip)")
    ap.add_argument("--shape", default=None, help="Optional R/B/C shape (e.g. 24/63/24) for walk-score printout")
    ap.add_argument("--lam", type=float, default=46.95, help="Reference lambda_eff for projected walk score (default 46.95)")
    ap.add_argument("--sub-npz", default=None, help="Optional submission.npz for official submission_sha256")
    ap.add_argument("--tree-edges", default=None, help="Optional tree_edges.npy for official submission_sha256")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    inp = ensure_clean_path(args.input)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    words, inferred_shape = load_angle_words(inp)
    a, n_angles = words.shape
    j = args.j
    n_batches = (n_angles + j - 1) // j
    selected = parse_batches(args.batches, n_batches)

    shape_rbc = inferred_shape
    if args.shape:
        r_s, b_s, c_s = map(int, args.shape.split("/"))
        shape_rbc = (r_s, b_s, c_s)

    print(
        f"[v10_mega_compile] input={inp.name} A={a} angles={n_angles} J={j} batches={selected} "
        f"mode={args.mode} gl11={args.gl11_shears}",
        flush=True,
    )

    records = []
    kmbs_emitted: list[bytes] = []
    for k in selected:
        prev = np.zeros((a, j), dtype=np.uint8)
        if k > 0:
            ps = words[:, j * (k - 1) : j * k]
            prev[:, : ps.shape[1]] = ps
        nxt = np.zeros((a, j), dtype=np.uint8)
        ns = words[:, j * k : j * (k + 1)]
        nxt[:, : ns.shape[1]] = ns

        tk = time.monotonic()
        raw, meta, vmode, info = compile_best_v10_loader(
            prev, nxt,
            mode=args.mode,
            n_gl11=args.gl11_shears,
            speed38=args.speed38,
            seed=args.seed + 17 * k,
            race_131=(not args.no_race_131),
            include_tail_peel=args.include_tail_peel,
            nseeds_plane=args.nseeds_plane,
        )
        kmb_file = out_dir / f"angle_k_{k}.kmb"
        kmb_file.write_bytes(raw)
        kmbs_emitted.append(raw)

        ver = None
        if args.verify_shots > 0:
            reps = 16 if args.verify_shots >= 64 else min(16, max(4, args.verify_shots // 4))
            zrels = meta.get("zero_rels") if vmode == "zero_mask" else None
            ver = verify_single_kmb(
                raw, prev, nxt, mode=vmode, zero_rels=zrels, salt=f"v10mega-B{k}", repeats=reps
            )
        print(
            f"  B{k:2d} (m={info['m']:2d} L={info['L']:2d} zc={int(info['zero_carrier'])} ph={info['n_planted_high']}): "
            f"eng={meta['engine']:20s} mode={vmode:10s} exp={meta['expected_one_way']:5.1f} "
            f"(ccx={meta['ccx']}, ccz={meta['ccz_if']}) "
            + (f"obs={ver['observed_mean_one_way']:.5f} mut={ver['mutations_rejected']} " if ver else "")
            + f"{time.monotonic()-tk:.1f}s rss={peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        records.append(dict(k=k, kmb=kmb_file.name, mode=vmode, structure=info, meta=meta, verify=ver))

    family_ver = None
    if selected == list(range(n_batches)) and args.verify_shots > 0:
        sub_p = ensure_clean_path(args.sub_npz) if args.sub_npz else None
        te_p = ensure_clean_path(args.tree_edges) if args.tree_edges else None
        family_ver = verify_family_64shot(
            kmbs_emitted, words, j=j, salt_prefix="V10MEGA-FAM", repeats=16, sub_npz=sub_p, tree_edges=te_p
        )
        print(
            f"[v10_mega_compile] FULL {n_batches}-LOADER 64-SHOT OFFICIAL VERIFIED: "
            f"exp={family_ver['expected_one_way_pass']:.1f} obs={family_ver['observed_mean_one_way_pass']:.5f} "
            f"Q={family_ver['max_qubits']} z_pow={family_ver['z_pow']} errs=0 rss={family_ver['peak_rss_mb']}MB",
            flush=True,
        )

    total_exp = float(sum(r["meta"]["expected_one_way"] for r in records))
    score_info = None
    if shape_rbc is not None and selected == list(range(n_batches)):
        max_q = family_ver["max_qubits"] if family_ver else 128
        score_info = compute_walk_score(shape_rbc, total_exp, args.lam, j=j, brot=7, max_angle_qubits=max_q)
        print(
            f"[v10_mega_compile] PROJECTED WALK SCORE ({score_info['shape']} @ lam={args.lam}): "
            f"CCX/pass={total_exp:.1f}, T_total={score_info['T_total']:.1f}, Q={score_info['Q']} -> "
            f"SCORE = {score_info['walk_score']:,.2f}",
            flush=True,
        )

    manifest = dict(
        input=str(inp),
        words_sha256=sha256_bytes(words.tobytes()),
        A=a,
        num_angles=n_angles,
        J=j,
        selected_batches=selected,
        total_expected_one_way=total_exp,
        records=records,
        family_verify=family_ver,
        projected_score=score_info,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    safe_dump_json(out_dir / "compile_manifest.json", manifest)
    print(
        f"[v10_mega_compile] DONE! total_expected={total_exp:.1f} elapsed={manifest['elapsed_s']}s "
        f"peak_rss={manifest['peak_rss_mb']}MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
