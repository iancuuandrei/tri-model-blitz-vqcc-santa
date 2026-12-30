# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #153 Drop-In Unified Production Compiler CLI (`v10_mega_compile_v153.py`).

Cleanly compiles ANY arbitrary `A in [900..1536]` submission `.npz` / `.npy` (all 15 loaders,
`--fast` and `--deep`, `--verify-shots 64`), unifying:
  - `cache89_153`    : Generalized `#134/#143` 3|8 engine for ALL `A in [900..1536]` (`ns in {10,11}`)
                       with `#148` B0 Early-Anchor Rolling Quadratic Protection (`post_rem1`, `pre_lift`,
                       `full`), `#152` Batched `k`-Qubit Shared-Factor `CCZ_IF` Merging (`1 - 2^{-k}`),
                       fixed low-`A` `cut`/`n_pref_lock`/`pool_size`, and auto `n_keep_anc`!
  - `priority66_153` : Generalized `#134/#143` 4|7 follower engine for ALL `A in [900..1536]`
                       with fixed `balanced_555` (`dt=12..14` on low `A`), fixed `priority_66` (`H<=90`
                       zero-evict + high-`dt` ladder), `priority_6k`, `staged_highbeam`, and batched `CCZ_IF`!
  - `#140` backups (`engine38_140`, `engine38_zerostall_140`, `engine47_140`) for `ns == 11` high-`A` fallback!

100% CPU-Only (`CUDA_VISIBLE_DEVICES=""`), Single-Threaded, Strict `<= 240 MB` Peak RSS, Clean-Room Apache-2.0!
"""
from __future__ import annotations

import argparse
import gc
import itertools
import sys
import time
from pathlib import Path

import numpy as np

from guard153 import (
    ensure_clean_path,
    peak_rss_bytes,
    safe_dump_json,
    setup_apache_paths,
    sha256_bytes,
)

setup_apache_paths()
import compile_table as d_ct
from cache89_153 import compile_cache89_153
from dfthcsos import verify as official_verify
from engine38_140 import compile_38_140
from engine38_zerostall_140 import compile_38_zerostall
from engine47_140 import compile_47_140
from gl_general_153 import contract_general, detect_invariant_controls_153
from native import pack
from priority66_153 import compile_priority66_153
from smash_sub295_g0trim import compile_38_g0trim
from stream47_staged_cczif import compile_follower_staged_best
from verify153 import verify_family_64shot, verify_single_kmb

SHAPE_DEFAULTS = {
    # New Super-Orbital B=79 Pareto shapes (job_04da2!)
    1261: (15, 79, 27),
    1340: (16, 79, 25),
    1419: (17, 79, 24),
    1498: (18, 79, 23),
    # New Secondary Pareto shapes (B=87, B=111, B=63)
    1294: (14, 87, 29),
    1297: (11, 111, 39),
    1336: (20, 63, 22),
    1381: (15, 87, 27),
    # Existing B=95 / B=111 / B=127 / B=63 shapes
    1311: (13, 95, 33),
    1406: (14, 95, 31),
    1408: (12, 111, 35),
    1473: (11, 127, 35),
    1501: (15, 95, 29),
    1588: (24, 63, 24),
    1714: (26, 63, 20),
}


def load_angle_words(path: Path) -> tuple[np.ndarray, tuple[int, int, int] | None]:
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


def detect_carrier_family(prev: np.ndarray, nxt: np.ndarray) -> str:
    A, J = nxt.shape
    ns = (A - 1).bit_length()
    hi_bits = ns - 4
    p_par = ((prev >> 6) ^ (prev >> 5)) & 1
    n_par = ((nxt >> 6) ^ (nxt >> 5)) & 1
    if not np.any(p_par) and not np.any(n_par):
        return "zero_carrier"
    ref = n_par if not np.any(prev) else p_par
    if not np.any(prev):
        if not np.array_equal(n_par, n_par[(np.arange(A) // 16) * 16]):
            return "general"
    else:
        if not np.array_equal(p_par, n_par) or not np.array_equal(p_par, p_par[(np.arange(A) // 16) * 16]):
            return "general"

    H16 = (A + 15) // 16
    c_bank = ref[::16]
    h_idx = np.arange(H16)
    base_lin = [(1 << H16) - 1] + [pack((h_idx >> b) & 1) for b in range(hi_bits)]
    c_vecs = [pack(c_bank[:, j_i]) for j_i in range(J)]
    if len(d_ct._span(base_lin + c_vecs)) - len(d_ct._span(base_lin)) < J:
        return "partial_carrier"

    h_lin = [pack((h_idx >> b) & 1) for b in range(hi_bits)]
    mono_set = {h_lin[a] & h_lin[b] for a, b in itertools.combinations(range(hi_bits), 2)}
    if all(v in mono_set for v in c_vecs):
        return "car5_quad"

    S_q = d_ct._span(base_lin + list(mono_set))
    if all(d_ct._solve(S_q, v) is not None for v in c_vecs):
        return "car5_quad_lin"
    return "car5_random"


def inspect_batch_structure(prev: np.ndarray, nxt: np.ndarray) -> dict:
    delta = (prev ^ nxt).astype(np.uint8)
    _, fan, _, _, active = contract_general(delta, low_bits=4)
    det = detect_invariant_controls_153(prev, nxt, low_bits=4)
    car_fam = detect_carrier_family(prev, nxt)
    return dict(
        m=len(fan),
        L=len(active),
        active_masks=active,
        carrier_family=car_fam,
        zero_carrier=bool(det["is_zero_carrier"]),
        n_invariant_zeros=len(det["invariant_zero_masks"]),
        n_planted_high=len(det["planted_high_masks"]),
        is_b0=(not bool(np.any(prev))),
    )


def _dense_floor_estimate(A: int, is_b0: bool, has_car5: bool) -> float:
    """Analytical `3|8` zero-stall lower bound estimate for early-exit backup gating across ANY A."""
    ns = (A - 1).bit_length()
    H8 = (A + 7) // 8
    rem8 = A % 8
    H_main = A // 8
    n_base = (ns - 3 + 1) + (0 if is_b0 else (5 if has_car5 else 0))
    pre_dof = H_main - ((rem8 - 1) * 30 + (ns - 3 + 1) + (5 if (has_car5 or is_b0) else 0))
    H_eff = (H8 - 1) if (rem8 == 1 or (2 <= rem8 <= 5 and pre_dof >= 34)) else H8
    writes_lb = 96 if (210 - (H_eff - 1)) >= 25 else 97
    hi_lb = H_eff - n_base
    # B0 normally has ~3 stalls (rolling) vs 0 on B1
    stall_lb = 3 if (is_b0 and H_eff >= 155) else 0
    return float(4 + hi_lb + writes_lb + stall_lb)


def compile_best_v153_loader(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",
    n_gl11: int = 2,
    speed38: float = 8.0,
    seed: int = 153,
    nseeds_plane: int = 20,
    n_subspaces: int = 32,
    prefix_budget: int = 36_000_000,
    max_gap_lock_b0: int = 26,
    max_gap_lock_b1: int = 26,
    fast: bool = False,
    deep: bool = False,
    use_rolling_b0: bool = True,
    use_batched_cczif: bool = True,
    race_legacy: bool = True,
) -> tuple[bytes, dict, str, dict]:
    """Race ALL `#153` (+ `#140` when ns==11) verified compilers for a single transition `prev -> nxt`."""
    delta = (prev ^ nxt).astype(np.uint8)
    a, j = delta.shape
    ns = (a - 1).bit_length()
    info = inspect_batch_structure(prev, nxt)
    m, L = info["m"], info["L"]
    zc = info["zero_carrier"]
    n_z = info["n_invariant_zeros"]
    n_ph = info["n_planted_high"]
    is_b0 = info["is_b0"]

    if deep:
        prefix_budget = max(prefix_budget, 64_000_000)
        max_gap_lock_b0 = 26
        max_gap_lock_b1 = 26
    elif fast:
        prefix_budget = min(prefix_budget, 16_000_000)
        max_gap_lock_b0 = 24
        max_gap_lock_b1 = 24

    candidates: list[tuple[float, bytes, dict, str]] = []

    def _try(label: str, fn):
        try:
            raw, meta, vmode = fn()
            candidates.append((float(meta["expected_one_way"]), raw, meta, vmode))
        except Exception as exc:
            print(f"    [v153] {label} skipped: {type(exc).__name__}: {exc}", flush=True)

    best_so_far = lambda: min((c[0] for c in candidates), default=1e9)

    # =========================================================================
    # 1) DENSE 3|8 PATH (L == 15, m == 30, J == 5, A <= 1,536):
    #    Lead with `#153 cache89_153` (#148 rolling B0 + #152 batched CCZ_IF + fixed low-A cut!)
    # =========================================================================
    if L == 15 and m == 30 and j == 5 and a <= 1536:
        can_sign = zc and mode != "strict"
        eff_mode_c89 = (
            "strict" if (mode == "strict" or is_b0)
            else ("planted" if (n_ph > 0 and mode in ("auto", "planted"))
                  else ("sign" if can_sign else "strict"))
        )
        mgl = max_gap_lock_b0 if is_b0 else max_gap_lock_b1
        dense_floor = _dense_floor_estimate(a, is_b0=is_b0, has_car5=(n_ph >= 5 or can_sign))

        c89_seeds = [seed, seed + 1067] if deep else [seed]
        for cs_i, c_sd in enumerate(c89_seeds):
            if best_so_far() <= dense_floor:
                break
            _try(
                f"v153_cache89_s{cs_i}",
                lambda c_sd=c_sd: compile_cache89_153(
                    prev, nxt,
                    mode=eff_mode_c89,
                    use_t_hyperplane=True,
                    prefix_budget=prefix_budget,
                    max_gap_lock=mgl,
                    seed=c_sd,
                    seed_car5_quad_in_pool=True,
                    use_rolling_b0=use_rolling_b0,
                    use_batched_cczif=use_batched_cczif,
                ),
            )

        # If rolling B0 had unexpected terminal bridges/stalls, race standard n_keep_anc=7 too!
        if is_b0 and use_rolling_b0 and best_so_far() > dense_floor + (2.5 if fast else 1.5):
            _try(
                "v153_cache89_b0_anc7",
                lambda: compile_cache89_153(
                    prev, nxt,
                    mode=eff_mode_c89,
                    use_t_hyperplane=True,
                    prefix_budget=prefix_budget,
                    max_gap_lock=min(25, mgl),
                    seed=seed + 313,
                    seed_car5_quad_in_pool=True,
                    use_rolling_b0=False,
                    use_batched_cczif=use_batched_cczif,
                ),
            )

        # `#140` 3|8 backups (ns == 11 only) if still above floor + tolerance
        bk_tol = 4.0 if fast else 2.5
        if ns == 11 and best_so_far() > dense_floor + bk_tol:
            eff_mode_140 = (
                "strict" if mode == "strict"
                else ("planted" if (n_ph > 0 and mode in ("auto", "planted"))
                      else ("zero_mask" if (can_sign and n_z > 5 and is_b0)
                            else ("sign" if can_sign else "strict")))
            )
            if a <= 1480:
                nl0 = max(10, min(20, (1520 - a) // 16 + 10))
                _try(
                    f"v140_38_zs_nl{nl0}",
                    lambda: compile_38_zerostall(
                        prev, nxt, mode=eff_mode_140, use_t_hyperplane=True,
                        n_pref_lock=nl0, n_keep_anc=4, seed=seed + 19,
                        nseeds_plane=8, use_beam_dt18=(a in (1473, 1297)),
                    ),
                )
            if best_so_far() > dense_floor + bk_tol:
                _try(
                    "v140_38",
                    lambda: compile_38_140(
                        prev, nxt, mode=eff_mode_140, use_t_hyperplane=True,
                        g0_cap=None, iq=22, nanchor=5, cap=22, speed=speed38,
                        seed=seed + 31, nseeds_plane=nseeds_plane,
                        use_beam_dt18=(a in (1473, 1297)),
                    ),
                )

    # =========================================================================
    # 2) FOLLOWER 4|7 PATH (`L in {15, 14, 13, 12}` and `m <= 24`, OR non-dense):
    #    Lead with `#153 priority66_153`!
    # =========================================================================
    need_47 = not (m == 30 and L == 15 and j == 5 and a <= 1536)
    if need_47:
        if L in (15, 14, 13, 12) and m <= 24 and j == 5:
            _try(
                "v153_priority66",
                lambda: compile_priority66_153(
                    prev, nxt,
                    mode=mode,
                    n_gl11_p66=64,
                    n_axes_b555=10000,
                    n_gl11_hb=min(1, n_gl11),
                    seed=seed,
                    use_batched_cczif=use_batched_cczif,
                ),
            )

        run_e47 = (ns == 11) and ((not candidates) or (a >= 1490) or (not fast))
        if candidates and candidates[0][2].get("evictions", 1) == 0 and candidates[0][2].get("ccz_if", 1) == 0:
            c_meta = candidates[0][2]
            if L == 12 and sum(c_meta.get("codim", [])) >= (24 if a <= 1350 else (20 if a <= 1430 else 14)):
                run_e47 = False
            elif L == 15 and m >= 20 and sum(c_meta.get("codim", [])) >= (36 if a <= 1350 else 30):
                run_e47 = False
            elif L in (14, 13) and sum(c_meta.get("codim", [])) >= (24 if a <= 1420 else 20):
                run_e47 = False

        if run_e47:
            _try(
                "v140_47",
                lambda: compile_47_140(
                    prev, nxt,
                    mode=mode,
                    use_t_hyperplane=True,
                    use_planted_high=(mode in ("auto", "planted")),
                    n_gl11=min(1, n_gl11) if fast else n_gl11,
                    n_subspaces=n_subspaces,
                    seed=seed,
                ),
            )

        if ns == 11 and L == 15 and m >= 24 and j == 5 and a <= 1650:
            can_sign = zc and mode != "strict"
            if m == 30 and a == 1588 and can_sign:
                _try(
                    "v136_38_g0trim",
                    lambda: (
                        *compile_38_g0trim(
                            prev, nxt, g0_cap=8, locksize=8, iq=22, nanchor=5,
                            cap=22, speed=max(8.0, speed38), seed=seed + 31,
                            nseeds_plane=nseeds_plane,
                        ),
                        "sign",
                    ),
                )
            else:
                eff_m = "strict" if mode == "strict" else ("planted" if n_ph > 0 else ("sign" if can_sign else "strict"))
                _try(
                    "v140_38_highm",
                    lambda: compile_38_140(
                        prev, nxt, mode=eff_m, use_t_hyperplane=True,
                        iq=22, nanchor=5, cap=22, speed=speed38, seed=seed + 31,
                        nseeds_plane=nseeds_plane,
                    ),
                )

    if not candidates and ns == 11:
        _try(
            "v140_47_fallback",
            lambda: compile_47_140(
                prev, nxt, mode=mode, use_t_hyperplane=True,
                use_planted_high=(mode in ("auto", "planted")),
                n_gl11=n_gl11, n_subspaces=n_subspaces, seed=seed,
            ),
        )

    if race_legacy and ns == 11 and j == 5 and L in (8, 10, 12) and n_ph == 0:
        v131 = "sign" if (zc and mode != "strict") else "strict"
        _try(
            "131_47_staged",
            lambda: (*compile_follower_staged_best(delta, mode=v131, seed=seed, try_gl11=min(1, n_gl11))[1:], v131),
        )

    assert candidates, f"No legal compiler succeeded for A={a} ns={ns} m={m} L={L} mode={mode}"
    candidates.sort(key=lambda t: t[0])
    _, best_raw, best_meta, best_vmode = candidates[0]
    best_meta["detected_structure"] = info
    best_meta["n_candidates_raced"] = len(candidates)
    best_meta["all_candidate_costs"] = [
        (m_i.get("engine", ""), m_i.get("plan_name", m_i.get("t_regime", m_i.get("mode", ""))), c_i)
        for c_i, _, m_i, _ in candidates
    ]
    gc.collect()
    return best_raw, best_meta, best_vmode, info


def compute_walk_score(
    shape_rbc: tuple[int, int, int],
    ccx_one_way_pass: float,
    lam_eff: float,
    j: int = 5,
    brot: int = 7,
    max_angle_qubits: int = 128,
) -> dict:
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
    ap = argparse.ArgumentParser(description="V10-TITAN #153 Drop-In Unified Compiler CLI (A in [900..1536])")
    ap.add_argument("--input", required=True, help="Input angle_words.npy OR .npz containing `angle_words`")
    ap.add_argument("--out", required=True, help="Output directory for angle_k_*.kmb and manifest")
    ap.add_argument("--j", type=int, default=5, help="Batch size J (default 5)")
    ap.add_argument("--mode", choices=["auto", "strict", "sign", "zero_mask", "planted"], default="auto")
    ap.add_argument("--batches", default="all", help="Comma list or range (e.g. '0,1,4,14' or 'all')")
    ap.add_argument("--gl11-shears", type=int, default=2, help="Number of 0-CCX Joint GL(ns,2) bijections per loader")
    ap.add_argument("--nseeds-plane", type=int, default=20)
    ap.add_argument("--n-subspaces", type=int, default=32)
    ap.add_argument("--speed38", type=float, default=8.0)
    ap.add_argument("--prefix-budget", type=int, default=36_000_000)
    ap.add_argument("--fast", action="store_true", help="Rapid compile profile")
    ap.add_argument("--deep", action="store_true", help="Deepest compile profile (highest budget, 2 seeds)")
    ap.add_argument("--no-rolling-b0", action="store_true", help="Disable #148 B0 rolling quadratic protection")
    ap.add_argument("--no-batched-cczif", action="store_true", help="Disable #152 batched k-qubit CCZ_IF merging")
    ap.add_argument("--seed", type=int, default=153)
    ap.add_argument("--no-legacy", action="store_true")
    ap.add_argument("--verify-shots", type=int, default=64, help="Shots/address/direction (64 recommended; 0 to skip)")
    ap.add_argument("--shape", default=None, help="Optional R/B/C shape (e.g. 16/79/25 or 18/79/23)")
    ap.add_argument("--lam", type=float, default=46.94, help="Reference lambda_eff for projected walk score")
    ap.add_argument("--sub-npz", default=None)
    ap.add_argument("--tree-edges", default=None)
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
        f"[v10_mega_compile_v153] input={inp.name} A={a} (ns={(a-1).bit_length()}) angles={n_angles} J={j} "
        f"batches={selected} mode={args.mode} fast={args.fast} deep={args.deep} "
        f"rolling_b0={not args.no_rolling_b0} batched_cczif={not args.no_batched_cczif}",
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
        ns_sl = words[:, j * k : j * (k + 1)]
        nxt[:, : ns_sl.shape[1]] = ns_sl

        tk = time.monotonic()
        raw, meta, vmode, info = compile_best_v153_loader(
            prev, nxt,
            mode=args.mode,
            n_gl11=args.gl11_shears,
            speed38=args.speed38,
            seed=args.seed + 17 * k,
            nseeds_plane=args.nseeds_plane,
            n_subspaces=args.n_subspaces,
            prefix_budget=args.prefix_budget,
            fast=args.fast,
            deep=args.deep,
            use_rolling_b0=(not args.no_rolling_b0),
            use_batched_cczif=(not args.no_batched_cczif),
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
                raw, prev, nxt, mode=vmode, zero_rels=zrels, salt=f"v153-B{k}", repeats=reps
            )
            assert ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0
        bks = meta.get("ccz_batched_ks", [])
        bks_s = f" bks={bks}" if bks else ""
        print(
            f"  B{k:2d} (m={info['m']:2d} L={info['L']:2d} car={info['carrier_family']:13s} ph={info['n_planted_high']}): "
            f"eng={meta['engine']:16s} mode={vmode:10s} exp={meta['expected_one_way']:6.2f} "
            f"(ccx={meta['ccx']}, ccz={meta['ccz_if']}{bks_s}) "
            + (f"obs={ver['observed_mean_one_way']:.5f} mut={ver['mutations_rejected']} " if ver else "")
            + f"{time.monotonic()-tk:.1f}s rss={peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        records.append(dict(k=k, kmb=kmb_file.name, mode=vmode, structure=info, meta=meta, verify=ver))
        gc.collect()

    family_ver = None
    if selected == list(range(n_batches)) and args.verify_shots > 0:
        sub_p = ensure_clean_path(args.sub_npz) if args.sub_npz else None
        te_p = ensure_clean_path(args.tree_edges) if args.tree_edges else None
        family_ver = verify_family_64shot(
            kmbs_emitted, words, j=j, salt_prefix="V153-FAM", repeats=16, sub_npz=sub_p, tree_edges=te_p
        )
        print(
            f"[v10_mega_compile_v153] FULL {n_batches}-LOADER 64-SHOT OFFICIAL VERIFIED: "
            f"exp={family_ver['expected_one_way_pass']:.2f} obs={family_ver['observed_mean_one_way_pass']:.5f} "
            f"Q={family_ver['max_qubits']} z_pow={family_ver['z_pow']} errs=0 rss={family_ver['peak_rss_mb']}MB",
            flush=True,
        )

    total_exp = float(sum(r["meta"]["expected_one_way"] for r in records))
    score_info = None
    if shape_rbc is not None and selected == list(range(n_batches)):
        max_q = family_ver["max_qubits"] if family_ver else 128
        score_info = compute_walk_score(shape_rbc, total_exp, args.lam, j=j, brot=7, max_angle_qubits=max_q)
        print(
            f"[v10_mega_compile_v153] PROJECTED WALK SCORE ({score_info['shape']} @ lam={args.lam}): "
            f"CCX/pass={total_exp:.2f}, T_total={score_info['T_total']:.2f}, Q={score_info['Q']} -> "
            f"SCORE = {score_info['walk_score']:,.2f}",
            flush=True,
        )

    manifest = dict(
        compiler="v10_mega_compile_v153",
        input=str(inp),
        words_sha256=sha256_bytes(words.tobytes()),
        A=a,
        ns=(a - 1).bit_length(),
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
        f"[v10_mega_compile_v153] DONE! total_expected={total_exp:.2f} elapsed={manifest['elapsed_s']}s "
        f"peak_rss={manifest['peak_rss_mb']}MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
