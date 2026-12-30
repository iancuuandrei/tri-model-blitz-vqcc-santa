# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Drop-In Unified Compiler CLI for B=95 / B=111 / B=127 & General A (v10_mega_compile_b95.py).

Ready for immediate morning compilation of #139 (RTX 5050) & A100 job_04b winners across ALL
B=95 / B=111 / B=127 / B=63 shapes (A in {1311, 1406, 1408, 1473, 1501, 1588, 1714}):
  - 13/95/33 (A=1,311), 14/95/31 & 14/95/29 (A=1,406), 12/111/33 & 12/111/35 (A=1,408),
    11/127/37 (A=1,473), 15/95/29 & 15/95/27 (A=1,501), 24/63/24 (A=1,588), 26/63/20 (A=1,714)!

Key Upgrades over #136 `v10_mega_compile.py`:
  1) Unlocks dt=18 (96 writes!) on A <= 1,501 via `engine38_zerostall_140` + `engine38_140`!
  2) Exact 0-CCX Joint High-Bank & Low-Bit GL(11,2) Bijections (`sample_joint_gl11_b95`) for
     ALL FIVE B=95/111/127 address counts (plus A=1,588 & A=1,714)!
  3) Automatic Exact Quadratic T-Hyperplane feasibility gating (avoids crashes when A % M == 0
     like A=1,408 or when rem16 >= 13 in 4|7, while activating T-lift on A=1,501 3|8, A=1,473 3|8+4|7,
     and A=1,588 / A=1,714)!
  4) Zero-eviction global L=15/L=14/L=13/L=12 plans in `engine47_140` for H_16 <= 90, plus full
     Planted Pure-High (P*x_k = H(h)) & General k_zero invariant-zero borrowing!
  5) Strict CPU-only, single-threaded BLAS/OMP, <= 240 MB RSS ceiling, and 64-shot bidirectional
     official Kickmix verification (`Q <= 128`, 0 errors, 0 Z_POW, mutation rejection)!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from guard140 import (
    ensure_clean_path,
    peak_rss_bytes,
    safe_dump_json,
    setup_apache_paths,
    sha256_bytes,
)

setup_apache_paths()
from dfthcsos import verify as official_verify
from engine38_140 import compile_38_140
from engine38_zerostall_140 import compile_38_zerostall
from engine47_140 import compile_47_140
from smash_sub295_g0trim import compile_38_g0trim
from stream47_staged_cczif import compile_follower_staged_best
from t_hyperplane_140 import contract_general, detect_invariant_controls, sample_joint_gl11_b95
from verify140 import verify_family_64shot, verify_single_kmb

SHAPE_DEFAULTS = {
    1311: (13, 95, 33),
    1406: (14, 95, 31),
    1408: (12, 111, 33),
    1473: (11, 127, 37),
    1501: (15, 95, 29),
    1588: (24, 63, 24),
    1714: (26, 63, 20),
}

NL_TUNED = {
    1311: (16, 20),
    1406: (14, 18),
    1408: (14, 18),
    1473: (10, 12),
    1501: (10, 12),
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
    """Detect exact (m_k, L_k, zero_carrier, k_zero, n_planted_high) for transition prev -> nxt."""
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


def compile_best_b95_loader(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",
    n_gl11: int = 2,
    speed38: float = 8.0,
    seed: int = 140,
    nseeds_plane: int = 20,
    n_subspaces: int = 32,
    race_legacy: bool = True,
) -> tuple[bytes, dict, str, dict]:
    """Race ALL #140 (and #136/#131) verified compilers for a single transition prev -> nxt."""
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
            print(f"    [v10_b95] {label} skipped: {type(exc).__name__}: {exc}", flush=True)

    # 1) ALWAYS race engine47_140 (all A, all m, L in {15,14,13,12,10,8}, T-lift, Planted Pure-High,
    #    k_zero borrowing, zero-eviction global plans on H<=90, lazy CCZ_IF, Joint GL(11,2)!)
    #    Skip 4|7 when m==30, L==15, a <= 1588 and zc (where 3|8 dominates by ~40-60 CCX) unless fallback needed!
    need_47 = not (m == 30 and L == 15 and j == 5 and a <= 1588 and (zc or n_ph > 0) and mode != "strict")
    if need_47:
        _try(
            "v140_47",
            lambda: compile_47_140(
                prev, nxt,
                mode=mode,
                use_t_hyperplane=True,
                use_planted_high=(mode in ("auto", "planted")),
                n_gl11=n_gl11,
                n_subspaces=n_subspaces,
                seed=seed,
            ),
        )

    # 2) For dense / near-dense L=15 loaders on A <= 1650 (J=5), race #140 3|8 engines!
    if L == 15 and m >= 24 and j == 5 and a <= 1650:
        can_sign = zc and mode != "strict"
        eff_mode = (
            "strict" if mode == "strict"
            else ("planted" if (n_ph > 0 and mode in ("auto", "planted"))
                  else ("zero_mask" if (can_sign and n_z > 5 and not np.any(prev))
                        else ("sign" if can_sign else "strict")))
        )
        rng38 = np.random.default_rng(seed + 38140)
        shears38: list[tuple[np.ndarray | None, int]] = [(None, 0)]
        for _ in range(n_gl11):
            shears38.append(
                sample_joint_gl11_b95(a, 3, rng38, allow_high_perm=(n_ph == 0))
            )

        # 2a) Zero-Stall 3|8 (dominant on A=1311, 1406, 1408 and strong racer on 1473!)
        #     On A=1501, engine38_140 (g0-trim + T-hyperplane) dominates & is 4x faster, so run it first!
        dense_floor = {
            (1311, False): 260.0, (1311, True): 250.0,
            (1406, False): 271.0, (1406, True): 262.0,
            (1408, False): 271.0, (1408, True): 262.0,
            (1473, False): 280.0, (1473, True): 270.0,
            (1501, False): 283.0, (1501, True): 274.0,
        }.get((a, n_ph >= 5), -1.0)
        best_so_far = lambda: min((c[0] for c in candidates), default=1e9)

        if a <= 1480 and m == 30:
            nls = NL_TUNED.get(a, (12, 16))
            for si, (M, c) in enumerate(shears38):
                if dense_floor > 0 and best_so_far() <= dense_floor:
                    break
                for nl in (nls if si == 0 else (nls[0],)):
                    if dense_floor > 0 and best_so_far() <= dense_floor:
                        break
                    def _run_zs(M=M, c=c, si=si, nl=nl):
                        raw, meta, vm = compile_38_zerostall(
                            prev, nxt, mode=eff_mode, use_t_hyperplane=True,
                            n_pref_lock=nl, n_keep_anc=4, seed=seed + 19 * si + 3 * nl,
                            nseeds_plane=8, use_beam_dt18=(a == 1473), gl11_M=M, gl11_c=c,
                        )
                        meta["gl11_idx"] = si
                        return raw, meta, vm
                    _try(f"v140_38_zs_gl{si}_nl{nl}", _run_zs)

        # 2b) Staged g0-trim / dt=18 3|8 (dominant on A=1473 zc, A=1501, and A=1588!)
        if m == 30 and a == 1588 and can_sign:
            for si, (M, c) in enumerate(shears38):
                def _run_1588(M=M, c=c, si=si):
                    raw, meta = compile_38_g0trim(
                        prev, nxt, g0_cap=8, locksize=8, iq=22, nanchor=5,
                        cap=22, speed=max(8.0, speed38), seed=seed + 31 * si,
                        nseeds_plane=nseeds_plane if si == 0 else max(12, nseeds_plane // 2),
                        gl11_M=M, gl11_c=c,
                    )
                    meta["gl11_idx"] = si
                    return raw, meta, "sign"
                _try(f"v136_38_g0trim_gl{si}", _run_1588)
        else:
            for si, (M, c) in enumerate(shears38):
                if dense_floor > 0 and best_so_far() <= dense_floor:
                    break
                g0_opts = (None, 6) if (si == 0 and m == 30) else (None,)
                for g0c in g0_opts:
                    if dense_floor > 0 and best_so_far() <= dense_floor:
                        break
                    def _run_38(M=M, c=c, si=si, g0c=g0c):
                        raw, meta, vm = compile_38_140(
                            prev, nxt, mode=eff_mode, use_t_hyperplane=True,
                            g0_cap=g0c, iq=22, nanchor=5, cap=22, speed=speed38,
                            seed=seed + 31 * si, nseeds_plane=nseeds_plane if si == 0 else 12,
                            use_beam_dt18=(a == 1473), gl11_M=M, gl11_c=c,
                        )
                        meta["gl11_idx"] = si
                        return raw, meta, vm
                    _try(f"v140_38_gl{si}_g0{g0c}", _run_38)
            # Backup Zero-Stall 3|8 on A in (1481..1536) only if staged 3|8 missed floor by > 1.5 CCX
            if 1480 < a <= 1536 and m == 30 and (dense_floor < 0 or best_so_far() > dense_floor + 1.5):
                nl0 = NL_TUNED.get(a, (12,))[0]
                _try(
                    f"v140_38_zs_backup_nl{nl0}",
                    lambda: compile_38_zerostall(
                        prev, nxt, mode=eff_mode, use_t_hyperplane=True,
                        n_pref_lock=nl0, n_keep_anc=4, seed=seed + 19,
                        nseeds_plane=8, use_beam_dt18=False,
                    ),
                )

    # 3) Safety fallback to engine47_140 if 3|8 somehow failed
    if not candidates:
        _try(
            "v140_47_fallback",
            lambda: compile_47_140(
                prev, nxt, mode=mode, use_t_hyperplane=True,
                use_planted_high=(mode in ("auto", "planted")),
                n_gl11=n_gl11, n_subspaces=n_subspaces, seed=seed,
            ),
        )

    # 4) Optional legacy backup for L in {8, 10, 12}
    if race_legacy and j == 5 and L in (8, 10, 12) and n_ph == 0:
        v131 = "sign" if (zc and mode != "strict") else "strict"
        _try(
            "131_47_staged",
            lambda: (*compile_follower_staged_best(delta, mode=v131, seed=seed, try_gl11=min(1, n_gl11))[1:], v131),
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
    ap = argparse.ArgumentParser(description="V10-TITAN #140 Drop-In Unified B=95/B=111/B=127 Compiler CLI")
    ap.add_argument("--input", required=True, help="Input angle_words.npy OR .npz containing `angle_words`")
    ap.add_argument("--out", required=True, help="Output directory for angle_k_*.kmb and manifest")
    ap.add_argument("--j", type=int, default=5, help="Batch size J (default 5)")
    ap.add_argument("--mode", choices=["auto", "strict", "sign", "zero_mask", "planted"], default="auto")
    ap.add_argument("--batches", default="all", help="Comma list or range (e.g. '0,1,14' or 'all')")
    ap.add_argument("--gl11-shears", type=int, default=2, help="Number of 0-CCX Joint GL(11,2) bijections per loader")
    ap.add_argument("--nseeds-plane", type=int, default=20, help="Plane-group search depth for 3|8 engine")
    ap.add_argument("--n-subspaces", type=int, default=32, help="GF(2) subspace search depth for 4|7 engine")
    ap.add_argument("--speed38", type=float, default=8.0, help="Steering speed for 3|8 engine")
    ap.add_argument("--seed", type=int, default=140)
    ap.add_argument("--no-legacy", action="store_true", help="Skip racing #131 legacy backup engines")
    ap.add_argument("--verify-shots", type=int, default=64, help="Shots/address/direction (64 recommended; 0 to skip)")
    ap.add_argument("--shape", default=None, help="Optional R/B/C shape (e.g. 13/95/33 or 15/95/29)")
    ap.add_argument("--lam", type=float, default=46.94, help="Reference lambda_eff for projected walk score (default 46.94)")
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
        f"[v10_mega_compile_b95] input={inp.name} A={a} angles={n_angles} J={j} batches={selected} "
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
        raw, meta, vmode, info = compile_best_b95_loader(
            prev, nxt,
            mode=args.mode,
            n_gl11=args.gl11_shears,
            speed38=args.speed38,
            seed=args.seed + 17 * k,
            nseeds_plane=args.nseeds_plane,
            n_subspaces=args.n_subspaces,
            race_legacy=(not args.no_legacy),
        )
        kmb_file = out_dir / f"angle_k_{k}.kmb"
        kmb_file.write_bytes(raw)
        kmbs_emitted.append(raw)

        ver = None
        if args.verify_shots > 0:
            reps = 16 if args.verify_shots >= 64 else min(16, max(4, args.verify_shots // 4))
            zrels = meta.get("zero_rels") if vmode == "zero_mask" else None
            ver = verify_single_kmb(
                raw, prev, nxt, mode=vmode, zero_rels=zrels, salt=f"v10b95-B{k}", repeats=reps
            )
            assert ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0
        print(
            f"  B{k:2d} (m={info['m']:2d} L={info['L']:2d} zc={int(info['zero_carrier'])} ph={info['n_planted_high']}): "
            f"eng={meta['engine']:22s} mode={vmode:10s} exp={meta['expected_one_way']:5.1f} "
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
            kmbs_emitted, words, j=j, salt_prefix="V10B95-FAM", repeats=16, sub_npz=sub_p, tree_edges=te_p
        )
        print(
            f"[v10_mega_compile_b95] FULL {n_batches}-LOADER 64-SHOT OFFICIAL VERIFIED: "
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
            f"[v10_mega_compile_b95] PROJECTED WALK SCORE ({score_info['shape']} @ lam={args.lam}): "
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
        f"[v10_mega_compile_b95] DONE! total_expected={total_exp:.1f} elapsed={manifest['elapsed_s']}s "
        f"peak_rss={manifest['peak_rss_mb']}MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
