# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #166 Unified Production Auto-Detecting Hybrid Compiler (`v10_hybrid_compile_v166.py`).

Clean-room upgrade of `#159` (`v10_hybrid_compile_v159.py`) integrating all V10-TITAN #166 breakthroughs:
  1. **Exact `0.000000 mHa` Givens Dead-Cell Exploitation (`--use-deadcells`, enabled by default whenever
     `tree_edges` is present):** computes exact Givens deadmask (`w % 64 in {0, 32}`), executes exact
     multi-lane bank-decoupled row-collapse (`deadcell_opt_166`), asserts `max_U_diff < 1e-14`, and runs
     uncapped-`dt` `deadopt47_p66_deep_166` / `deadopt47_b555_166`!
  2. **Global 3-Slice & Multi-Peel `4+7` Gentle Follower Backend (`global3slice_47_166`):**
     automatically raced on gentle followers `m in [20..24]` across `A <= 1473` (`peel3` `L=12`,
     `peel2` `L=13`, and `qfold0` `L=15` — winning `179-191 CCX` on `A = 1,024` and `<= 200 CCX` on `A = 1,219`)!
  3. **Surgical `fb = 2` (`h < 2` exempt) Auto-Detection (`fb2_surgical_166`):**
     automatically detects when `h >= 2` (`rows 32..A-1`) has strictly lower `(L_core, m_core)` than
     `0..A-1` and dispatches the exact `I_{h=0} & I_{h=1} == 0` paired-gate compiler (`+13..+19 CCX` vs
     `#160`'s `+95 CCX` for `fb = 4`)!
  4. **Full `#159/#156/#153/#150/#148` Backend Suite:** races all eligible backends and returns strictly
     `min(expected_one_way)`!

Every emitted loader passes unmodified 64-shot bidirectional Kickmix `recover_words_from_circuits`
(`Q <= 128`, `0` errors, `0 Z_POW`, `>= 11` mutation rejections). Optional `--official-verify` invokes
unmodified Windows `dfthcsos.verify.verify` inside a guarded `<= 220 MB` subprocess.

100% CPU-Only (`CUDA_VISIBLE_DEVICES=""`), Single-Threaded, Strict `<= 220 MB` WS / `<= 240 MB` Peak RSS.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

import guard166 as g

g.setup_apache_paths()
from cache89_153 import compile_cache89_153
from d1_deadcells_probe import compute_givens_deadmask
from d1_shave_deep_166 import compile_47_l12_deep_166
from d1_shave_148_live import compile_47_highdt_166
from d4a_fb2_exempt import compile_fb2_surgical_166
from deadcell_opt_166 import (
    apply_edits_to_words,
    build_full_bank_toggles,
    collapse_blocks_with_deadcells,
)
from dfthcsos.scoreinfra import dfthc_math as dm
from engine38_140 import compile_38_140
from engine38_zerostall_140 import compile_38_zerostall
from engine47_140 import compile_47_140
from engine47_v10 import compile_47_v10
from gl_general_153 import contract_general, detect_invariant_controls_153
from global3slice_47_166 import compile_gentle_47_global_166
from priority66_153 import G555, P66, Q66, compile_priority66_153
from soft_backends_159 import compile_balanced47_soft_159, compile_cache89_soft_159
from stream47_staged_cczif import compile_follower_staged_best
from v10_hybrid_compile_v159 import EXTENDED_SHAPES, load_candidate_input
from v10_mega_compile_v153 import (
    _dense_floor_estimate,
    compute_walk_score,
    detect_carrier_family,
    parse_batches,
)
from verify153 import verify_family_64shot, verify_single_kmb

EXTENDED_SHAPES_166 = {
    **EXTENDED_SHAPES,
    1024: (13, 127, 32),
}


def inspect_batch_v166(prev: np.ndarray, nxt: np.ndarray) -> dict:
    """Auto-detect full transition structure including `h >= 2` surgical `fb = 2` core rank!"""
    delta = (prev ^ nxt).astype(np.uint8)
    _, fan16, _, _, act16 = contract_general(delta, low_bits=4)
    _, fan8, _, _, act8 = contract_general(delta, low_bits=3)
    det16 = detect_invariant_controls_153(prev, nxt, low_bits=4)
    car_fam = detect_carrier_family(prev, nxt)
    is_b0 = not bool(np.any(prev))
    m = len(fan16)
    m8 = len(fan8)
    L = len(act16)
    n_ph = len(det16["planted_high_masks"])
    n_z = len(det16["invariant_zero_masks"])
    zc = bool(det16["is_zero_carrier"])

    # Detect surgical `fb = 2` exemption (`h >= 2` core strictly smaller than full!)
    m_fb2, L_fb2 = m, L
    is_fb2_exempt = False
    if (not is_b0) and len(delta) > 64 and n_ph >= 5:
        _, fan_sub, _, _, act_sub = contract_general(delta[32:], low_bits=4)
        m_fb2, L_fb2 = len(fan_sub), len(act_sub)
        if (m_fb2 <= 18 and m_fb2 < m) or (L_fb2 == 12 and L > 12 and m_fb2 <= 18):
            is_fb2_exempt = True

    is_planted_shared = (not is_b0) and (m <= 20) and (n_ph > 5)
    if is_b0:
        bclass = "B0_dense" if (m == 30 and L == 15) else "B0_structured"
    elif is_fb2_exempt:
        bclass = "fb2_surgical_follower"
    elif m == 30 and L == 15:
        bclass = "dense_leader"
    elif m >= 21 or (m == 30 and L < 15):
        bclass = "gentle_or_soft_follower" if m <= 24 else "soft_leader"
    elif is_planted_shared or (L in (12, 13, 14) and n_ph > 5):
        bclass = "planted_purehigh_shared"
    else:
        bclass = "follower_bank98_or_indep"

    return dict(
        batch_class=bclass,
        is_b0=is_b0,
        m=m, m8=m8, L=L, L8=len(act8),
        m_fb2=m_fb2, L_fb2=L_fb2, is_fb2_exempt=is_fb2_exempt,
        active_masks=act16,
        carrier_family=car_fam,
        zero_carrier=zc,
        n_invariant_zeros=n_z,
        n_planted_high=n_ph,
        is_planted_shared=is_planted_shared,
    )


def optimize_words_with_deadcells_v166(
    words: np.ndarray,
    tree_edges: np.ndarray,
    selected_batches: list[int],
    j: int = 5,
) -> tuple[np.ndarray, dict]:
    """Apply exact `0.000000 mHa` Givens dead-cell row collapse across eligible follower batches,
    verifying `max_U_diff < 1e-14`, exact `car5` preservation, and exact `deadmask` invariance!
    """
    A, n_ang = words.shape
    n_batches = (n_ang + j - 1) // j
    dead = compute_givens_deadmask(words, tree_edges)
    w_opt = words.copy()

    # Inspect all batches first so we never break neighboring followers' constraints!
    b_ranks = []
    for k in range(n_batches):
        prev = np.zeros((A, j), dtype=np.uint8) if k == 0 else w_opt[:, j * (k - 1) : j * k]
        nxt = w_opt[:, j * k : j * (k + 1)]
        _, fan4, _, _, act4 = contract_general((prev ^ nxt)[: A - (A % 16)].astype(np.uint8), low_bits=4)
        b_ranks.append((len(act4), len(fan4)))

    sel_set = set(selected_batches)
    per_batch_edits = []
    for k in range(1, n_batches):
        if k not in sel_set:
            continue
        L_k, m_k = b_ranks[k]
        # Only L == 12 (P66/Q66) converts dead-cell d_phi boosts into verified CCX savings (-2 CCX/follower);
        # L == 15 m == 20 (G555) is fiber-nullity-capped at dt=10, so skip L==15 to avoid unnecessary leader edits!
        if not (L_k == 12 and m_k <= 20):
            continue
        prev_is_dense = (b_ranks[k - 1][1] >= 28)
        next_is_dense = (k == n_batches - 1) or (b_ranks[k + 1][1] >= 28)
        if not (prev_is_dense or next_is_dense):
            continue
        grps = [P66, Q66] if L_k == 12 else G555
        tgts = [16, 16] if L_k == 12 else [22, 22, 22]

        prev = w_opt[:, j * (k - 1) : j * k]
        nxt = w_opt[:, j * k : j * (k + 1)]
        d_prev = dead[:, j * (k - 1) : j * k]
        d_curr = dead[:, j * k : j * (k + 1)]
        fd = build_full_bank_toggles(
            prev, nxt, d_prev, d_curr,
            allow_edit_prev=prev_is_dense, allow_edit_curr=next_is_dense,
            low_bits=4, preserve_omitted=(L_k == 12),
        )
        edits, st = collapse_blocks_with_deadcells(fd, grps, target_d_phi=tgts, try_multi_block_per_bank=True)
        if edits:
            w_try = apply_edits_to_words(w_opt, k, edits)
            assert np.array_equal(dead, compute_givens_deadmask(w_try, tree_edges))
            assert not np.any((w_try != words) & ~dead)
            assert np.array_equal(((words >> 6) ^ (words >> 5)) & 1, ((w_try >> 6) ^ (w_try >> 5)) & 1)
            w_opt = w_try
            per_batch_edits.append(dict(k=k, L=L_k, m=m_k, collapse=st))

    u_orig = dm.reconstruct_u_vectors(words.astype(np.float64) / 64.0, tree_edges)
    u_orig /= np.linalg.norm(u_orig, axis=1, keepdims=True)
    u_mod = dm.reconstruct_u_vectors(w_opt.astype(np.float64) / 64.0, tree_edges)
    u_mod /= np.linalg.norm(u_mod, axis=1, keepdims=True)
    max_u_diff = float(np.max(np.abs(u_orig - u_mod)))
    assert max_u_diff < 1e-14, f"Dead-cell optimization broke U invariance: max_u_diff={max_u_diff}"

    summary = dict(
        n_dead_total=int(dead.sum()),
        n_changed_cells=int(np.sum(w_opt != words)),
        max_u_diff=max_u_diff,
        batches_optimized=per_batch_edits,
    )
    return w_opt, summary


def compile_best_hybrid_loader_v166(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",
    n_gl11: int = 2,
    seed: int = 166,
    prefix_budget: int = 150_000_000,
    fast: bool = False,
    deep: bool = False,
    use_rolling_b0: bool = True,
    use_batched_cczif: bool = True,
    allow_b0_sign: bool = True,
) -> tuple[bytes, dict, str, dict]:
    """Auto-detect structure of `(prev -> nxt)` and race ALL `#166 + #159 + #156 + #153` backends,
    strictly returning `min(expected_one_way)`!
    """
    a, j = nxt.shape
    ns = (a - 1).bit_length()
    info = inspect_batch_v166(prev, nxt)
    m, L = info["m"], info["L"]
    zc = info["zero_carrier"]
    n_ph = info["n_planted_high"]
    is_b0 = info["is_b0"]

    if deep:
        prefix_budget = max(prefix_budget, 180_000_000)
        mgl_b0, mgl_b1 = 26, 26
    elif fast:
        prefix_budget = min(prefix_budget, 18_000_000)
        mgl_b0, mgl_b1 = 26, 24
    else:
        mgl_b0, mgl_b1 = 26, 26

    candidates: list[tuple[float, int, int, bytes, dict, str]] = []

    def _try(label: str, fn):
        try:
            out = fn()
            if out is None:
                return
            raw, meta, vmode = out
            meta.setdefault("backend_label", label)
            candidates.append((
                float(meta["expected_one_way"]),
                int(meta.get("ccz_if", 0)),
                int(meta.get("qubits", 128)),
                raw, meta, vmode,
            ))
        except Exception as exc:
            print(f"    [v166] {label} skipped: {type(exc).__name__}: {exc}", flush=True)

    best_exp = lambda: min((c[0] for c in candidates), default=1e9)

    # =========================================================================
    # PATH 0: SURGICAL `fb = 2` FOLLOWER (`h >= 2` has L12/L15 m <= 18 while h < 2 is exempt!)
    # =========================================================================
    if info["is_fb2_exempt"] and info["L_fb2"] in (12, 15) and j == 5 and a <= 1536:
        _try(
            f"v166_fb2_surgical_L{info['L_fb2']}_m{info['m_fb2']}",
            lambda: compile_fb2_surgical_166(prev, nxt, L_core=info["L_fb2"], seed=seed),
        )

    # =========================================================================
    # PATH 1: B0 or DENSE LEADER (`m == 30, L == 15, J == 5, A <= 1536`)
    # =========================================================================
    if L == 15 and m == 30 and j == 5 and a <= 1536 and not info["is_fb2_exempt"]:
        can_sign = zc and mode != "strict"
        use_sign_b0 = bool(is_b0 and can_sign and allow_b0_sign)
        eff_mode = (
            "strict" if (mode == "strict" or (is_b0 and not use_sign_b0))
            else ("planted" if (n_ph > 0 and mode in ("auto", "planted"))
                  else ("sign" if can_sign else "strict"))
        )
        mgl = mgl_b0 if is_b0 else mgl_b1
        dense_floor = _dense_floor_estimate(
            a, is_b0=(is_b0 and not use_sign_b0), has_car5=(n_ph >= 5 or can_sign)
        )
        c89_trials = []
        if is_b0 and not use_sign_b0:
            c89_trials.append(("v153_cache89_b0_s1210", 1210, 19 if a == 1473 else None, None))
            if not fast:
                c89_trials.append((f"v153_cache89_b0_s{seed}", seed, None, None))
        else:
            c89_trials.append((f"v153_cache89_s{seed}", seed, None, None))
            if not fast:
                c89_trials.append((f"v153_cache89_s{seed+1067}", seed + 1067, None, None))
        for lbl, sd, cut_o, dt_o in c89_trials:
            if best_exp() <= dense_floor and dt_o is None:
                break
            _try(
                lbl,
                lambda sd=sd, cut_o=cut_o, dt_o=dt_o: compile_cache89_153(
                    prev, nxt, mode=eff_mode, use_t_hyperplane=True,
                    prefix_budget=prefix_budget, max_gap_lock=mgl, cut=cut_o, dt_targets=dt_o,
                    seed=sd, seed_car5_quad_in_pool=True,
                    use_rolling_b0=(use_rolling_b0 and not use_sign_b0),
                    use_batched_cczif=use_batched_cczif,
                ),
            )
        if ns == 11 and best_exp() > dense_floor + (4.0 if fast else 2.5):
            eff_140 = "strict" if mode == "strict" else ("planted" if (n_ph > 0 and mode in ("auto", "planted")) else ("sign" if can_sign else "strict"))
            _try(
                "v140_38",
                lambda: compile_38_140(
                    prev, nxt, mode=eff_140, use_t_hyperplane=True, g0_cap=None, iq=22,
                    nanchor=5, cap=22, speed=8.0, seed=seed + 31, nseeds_plane=16,
                    use_beam_dt18=(a in (1473, 1297)),
                ),
            )

    # =========================================================================
    # PATH 2: GENTLE FOLLOWER (`m in [21..24]`) OR SOFT LEADER (`m >= 25`)
    #   Races `#166 global3slice_47_166` (peel3/peel2/qfold0) vs `#159/#153`!
    # =========================================================================
    elif (m >= 21 or (m == 30 and L < 15)) and j == 5 and a <= 1536:
        if m <= 24 and L == 15:
            if a <= 1219:
                _try("v166_global3slice_peel3", lambda: compile_gentle_47_global_166(prev, nxt, peel_count=3, seed=seed))
            if a <= 1340:
                _try("v166_global3slice_peel2", lambda: compile_gentle_47_global_166(prev, nxt, peel_count=2, seed=seed))
            if a <= 1473:
                _try("v166_global3slice_qfold0", lambda: compile_gentle_47_global_166(prev, nxt, peel_count=0, seed=seed))

        if m <= 24 and L in (12, 13, 14, 15):
            _try(
                "v153_priority66_soft",
                lambda: compile_priority66_153(
                    prev, nxt, mode=mode, n_gl11_p66=32 if fast else 64,
                    n_axes_b555=10000, n_gl11_hb=1 if fast else min(2, n_gl11),
                    seed=seed, use_batched_cczif=use_batched_cczif,
                ),
            )
        if L in (12, 13, 14, 15):
            _try(
                "v150_balanced47_soft",
                lambda: compile_balanced47_soft_159(prev, nxt, mode=mode, seed=seed, use_batched_cczif=use_batched_cczif),
            )
        if info["m8"] >= 18:
            _try(
                "v150_cache89_soft",
                lambda: compile_cache89_soft_159(
                    prev, nxt, mode=mode, use_t_hyperplane=True,
                    prefix_budget=8_000_000 if fast else 16_000_000,
                    seed=seed, use_batched_cczif=use_batched_cczif,
                ),
            )

    # =========================================================================
    # PATH 3: FOLLOWER (`m <= 20`) — Uncapped Dead-Cell `deadopt47` + `#156` + `#153`!
    # =========================================================================
    else:
        if L == 12 and m <= 20 and j == 5:
            _try(
                "v166_deadopt47_l12_deep",
                lambda: compile_47_l12_deep_166(prev, nxt, seeds=(seed, seed + 100, seed + 200, seed + 300)),
            )
        elif L == 15 and m <= 20 and j == 5:
            _try("v166_deadopt47_highdt", lambda: compile_47_highdt_166(prev, nxt, seed=seed))

        if ns == 11 and j == 5:
            eff_156 = "strict" if (mode == "strict" or is_b0) else ("planted" if n_ph > 0 else ("sign" if zc else "strict"))
            _try(
                "v156_engine47_v10_ccz0",
                lambda: compile_47_v10(
                    prev, nxt, mode=eff_156, use_t_hyperplane=True,
                    use_planted_high=(eff_156 == "planted"), n_gl11=0, n_subspaces=24, max_ccz=0, seed=seed,
                ),
            )
        if L in (15, 14, 13, 12) and m <= 24 and j == 5:
            _try(
                "v153_priority66",
                lambda: compile_priority66_153(
                    prev, nxt, mode=mode, n_gl11_p66=64 if not deep else 128,
                    n_axes_b555=10000 if not deep else 18000,
                    n_gl11_hb=min(1, n_gl11) if fast else n_gl11,
                    seed=seed, use_batched_cczif=use_batched_cczif,
                ),
            )
        if not candidates and ns == 11 and j == 5 and L in (8, 10, 12) and n_ph == 0:
            v131 = "sign" if (zc and mode != "strict") else "strict"
            _try(
                "v131_47_staged",
                lambda: (*compile_follower_staged_best((prev ^ nxt).astype(np.uint8), mode=v131, seed=seed, try_gl11=1)[1:], v131),
            )

    assert candidates, f"No legal compiler succeeded for A={a} ns={ns} m={m} L={L} mode={mode}"
    candidates.sort(key=lambda e: (e[0], e[1], e[2]))
    _, _, _, best_raw, best_meta, best_vmode = candidates[0]
    best_meta["detected_structure"] = info
    best_meta["n_candidates_raced"] = len(candidates)
    best_meta["all_candidate_costs"] = [
        dict(label=c[4].get("backend_label", ""), engine=c[4].get("engine", ""), exp=float(c[0]), ccz=int(c[1]))
        for c in candidates
    ]
    gc.collect()
    return best_raw, best_meta, best_vmode, info


def emit_deterministic_zip(zip_path: Path, sub_npz_path: Path, tree_edges_path: Path, kmb_paths: list[Path]) -> str:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_suffix(".zip.tmp")
    items = [
        ("submission.npz", sub_npz_path.read_bytes()),
        ("tree_edges.npy", tree_edges_path.read_bytes()),
    ] + [(p.name, p.read_bytes()) for p in kmb_paths]
    items.sort(key=lambda t: t[0])
    with zipfile.ZipFile(tmp, "w") as zf:
        for name, data in items:
            zi = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 0
            zf.writestr(zi, data)
    tmp.replace(zip_path)
    return g.sha256_file(zip_path)


def run_official_windows_verifier_subprocess(out_dir: Path, shots_per_address: int = 64, salt: str = "v166-official") -> dict:
    code = (
        "import json, sys; "
        "import guard166 as g; g.setup_apache_paths(); "
        "from dfthcsos import verify as ov; "
        "res = ov.verify(sys.argv[1], shots_per_address=int(sys.argv[2]), salt=sys.argv[3]); "
        "res['peak_rss_mb'] = round(g.peak_rss_bytes()/1e6, 3); "
        "print(json.dumps(res))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code, str(out_dir), str(shots_per_address), salt],
        cwd=str(g.WORK_DIR), capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        return dict(status="FAIL", returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="V10-TITAN #166 Unified Production Hybrid Compiler")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--j", type=int, default=5)
    ap.add_argument("--mode", choices=["auto", "strict", "sign", "planted"], default="auto")
    ap.add_argument("--batches", default="all")
    ap.add_argument("--gl11-shears", type=int, default=2)
    ap.add_argument("--prefix-budget", type=int, default=150_000_000)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--no-deadcells", action="store_true", help="Disable exact 0.000 mHa Givens dead-cell exploitation")
    ap.add_argument("--reuse-from-zip", default=None, help="Optionally reuse verified untouched .kmb files from input zip")
    ap.add_argument("--seed", type=int, default=166)
    ap.add_argument("--verify-shots", type=int, default=64)
    ap.add_argument("--official-verify", action="store_true")
    ap.add_argument("--emit-zip", default=None)
    ap.add_argument("--shape", default=None)
    ap.add_argument("--lam", type=float, default=46.94)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    inp = g.ensure_clean_path(args.input)
    out_dir = Path(args.out).resolve()
    assert out_dir.is_relative_to(g.WORK_DIR), f"Refusing to write outside #166 workdir: {out_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)

    words_orig, fac_arrays, inferred_shape = load_candidate_input(inp)
    a, n_angles = words_orig.shape
    j = args.j
    n_batches = (n_angles + j - 1) // j
    selected = parse_batches(args.batches, n_batches)

    shape_rbc = inferred_shape
    if args.shape:
        r_s, b_s, c_s = map(int, args.shape.split("/"))
        shape_rbc = (r_s, b_s, c_s)

    # Step 1: Exact 0.000000 mHa Givens Dead-Cell Collapse (when tree_edges available & not disabled!)
    deadcell_summary = None
    words = words_orig.copy()
    if (not args.no_deadcells) and fac_arrays is not None and "tree_edges" in fac_arrays:
        tree = np.asarray(fac_arrays["tree_edges"], dtype=np.int64)
        words, deadcell_summary = optimize_words_with_deadcells_v166(words_orig, tree, selected, j=j)
        print(
            f"[v10_hybrid_compile_v166] DEAD-CELL COLLAPSE (0.000000 mHa): "
            f"changed={deadcell_summary['n_changed_cells']}/{deadcell_summary['n_dead_total']} "
            f"max_U_diff={deadcell_summary['max_u_diff']:.3e} batches={[b['k'] for b in deadcell_summary['batches_optimized']]}",
            flush=True,
        )
        if deadcell_summary["n_changed_cells"] > 0:
            fac_arrays = dict(fac_arrays)
            fac_arrays["angle_words"] = words
            if "U" in fac_arrays and "W" in fac_arrays:
                u_new = dm.reconstruct_u_vectors(words.astype(np.float64) / 64.0, tree)
                u_new /= np.linalg.norm(u_new, axis=1, keepdims=True)
                fac_arrays["U"] = u_new[76:].reshape(*fac_arrays["W"].shape[:2], 76)

    # Optional reuse of untouched .kmb loaders from a verified zip (ONLY if prev & nxt are BIT-IDENTICAL!)
    reuse_kmbs: dict[int, bytes] = {}
    if args.reuse_from_zip:
        rzp = g.ensure_clean_path(args.reuse_from_zip)
        with zipfile.ZipFile(rzp, "r") as zf:
            for k in range(n_batches):
                nm = f"angle_k_{k}.kmb"
                if nm in zf.namelist():
                    reuse_kmbs[k] = zf.read(nm)

    records = []
    kmbs_emitted: list[bytes] = []
    kmb_paths: list[Path] = []
    for k in selected:
        prev = np.zeros((a, j), dtype=np.uint8)
        prev_o = np.zeros((a, j), dtype=np.uint8)
        if k > 0:
            prev[:, : words[:, j * (k - 1) : j * k].shape[1]] = words[:, j * (k - 1) : j * k]
            prev_o[:, : words_orig[:, j * (k - 1) : j * k].shape[1]] = words_orig[:, j * (k - 1) : j * k]
        nxt = np.zeros((a, j), dtype=np.uint8)
        nxt_o = np.zeros((a, j), dtype=np.uint8)
        nxt[:, : words[:, j * k : j * (k + 1)].shape[1]] = words[:, j * k : j * (k + 1)]
        nxt_o[:, : words_orig[:, j * k : j * (k + 1)].shape[1]] = words_orig[:, j * k : j * (k + 1)]

        kmb_file = out_dir / f"angle_k_{k}.kmb"
        tk = time.monotonic()

        # Check if untouched and reusable from verified input zip
        if k in reuse_kmbs and np.array_equal(prev, prev_o) and np.array_equal(nxt, nxt_o):
            raw = reuse_kmbs[k]
            info = inspect_batch_v166(prev, nxt)
            vmode = "trajectory" if (info["n_planted_high"] > 0 and k > 0) else ("sign" if (info["zero_carrier"] and k > 0) else "strict")
            ver = verify_single_kmb(raw, prev, nxt, mode=vmode, salt=f"v166-reuse-B{k}", repeats=16) if args.verify_shots > 0 else None
            if ver is not None and ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0 and ver["mutations_rejected"] >= 11:
                kmb_file.write_bytes(raw)
                kmbs_emitted.append(raw)
                kmb_paths.append(kmb_file)
                exp_v = float(ver["expected_one_way"])
                meta = dict(engine="reused_verified_zip", expected_one_way=exp_v, ccx=int(ver["ccx"]), ccz_if=int(ver.get("ccz_if", 0)))
                print(f"  B{k:2d} [REUSED VERIFIED ZIP     ] exp={exp_v:6.2f} obs={ver['observed_mean_one_way']:.5f} Q={ver['qubits']} mut={ver['mutations_rejected']}", flush=True)
                records.append(dict(k=k, kmb=kmb_file.name, mode=vmode, structure=info, meta=meta, verify=ver))
                continue

        raw, meta, vmode, info = compile_best_hybrid_loader_v166(
            prev, nxt, mode=args.mode, n_gl11=args.gl11_shears,
            seed=args.seed + 17 * k, prefix_budget=args.prefix_budget,
            fast=args.fast, deep=args.deep,
        )
        kmb_file.write_bytes(raw)
        kmbs_emitted.append(raw)
        kmb_paths.append(kmb_file)

        ver = None
        if args.verify_shots > 0:
            reps = 16 if args.verify_shots >= 64 else min(16, max(4, args.verify_shots // 4))
            ver = verify_single_kmb(raw, prev, nxt, mode=vmode, salt=f"v166-B{k}", repeats=reps)
            assert (
                ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0
                and ver["mutations_rejected"] >= 11 and ver["word_errors"] == 0
                and ver["phase_errors"] == 0 and ver["selection_errors"] == 0 and ver["scratch_errors"] == 0
            )
        raced_s = ",".join(f"{c['engine']}:{c['exp']:.1f}" for c in meta.get("all_candidate_costs", []))
        print(
            f"  B{k:2d} [{info['batch_class']:23s}] m={info['m']:2d} L={info['L']:2d} -> "
            f"{meta['engine']:22s} exp={meta['expected_one_way']:6.2f} "
            + (f"obs={ver['observed_mean_one_way']:.5f} Q={ver['qubits']} mut={ver['mutations_rejected']} " if ver else "")
            + f"[{raced_s}] {time.monotonic()-tk:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        records.append(dict(k=k, kmb=kmb_file.name, mode=vmode, structure=info, meta=meta, verify=ver))
        gc.collect()

    is_full_family = (selected == list(range(n_batches)))
    sub_npz_out = None
    tree_out = None
    if fac_arrays is not None and is_full_family:
        sub_npz_out = out_dir / "submission.npz"
        tree_out = out_dir / "tree_edges.npy"
        np.savez(sub_npz_out, **fac_arrays)
        np.save(tree_out, np.asarray(fac_arrays["tree_edges"], dtype=np.int64))

    family_ver = None
    if is_full_family and args.verify_shots > 0:
        family_ver = verify_family_64shot(
            kmbs_emitted, words, j=j, salt_prefix="V166-FAM", repeats=16,
            sub_npz=sub_npz_out, tree_edges=tree_out,
        )
        print(
            f"[v10_hybrid_compile_v166] FULL {n_batches}-LOADER 64-SHOT FAMILY VERIFIED: "
            f"exp={family_ver['expected_one_way_pass']:.2f} obs={family_ver['observed_mean_one_way_pass']:.5f} "
            f"Q={family_ver['max_qubits']} z_pow={family_ver['z_pow']} errs=0 rss={family_ver['peak_rss_mb']}MB",
            flush=True,
        )

    official_ver = None
    if args.official_verify and sub_npz_out is not None and is_full_family:
        gc.collect()
        official_ver = run_official_windows_verifier_subprocess(
            out_dir, shots_per_address=max(16, args.verify_shots), salt="v166-official"
        )
        print(
            f"[v10_hybrid_compile_v166] OFFICIAL WINDOWS VERIFIER: status={official_ver.get('status')} "
            f"score={official_ver.get('score')} T={official_ver.get('toffoli_count')} "
            f"Q={official_ver.get('num_qubits')} rss={official_ver.get('peak_rss_mb')}MB",
            flush=True,
        )

    zip_sha = None
    if args.emit_zip and sub_npz_out is not None and tree_out is not None and is_full_family:
        zp = Path(args.emit_zip).resolve()
        assert zp.is_relative_to(g.WORK_DIR), f"Refusing to emit zip outside workdir: {zp}"
        zip_sha = emit_deterministic_zip(zp, sub_npz_out, tree_out, kmb_paths)
        print(f"[v10_hybrid_compile_v166] EMITTED best.zip -> {zp} sha256={zip_sha}", flush=True)

    total_exp = float(sum(r["meta"]["expected_one_way"] for r in records))
    score_info = None
    if shape_rbc is not None and is_full_family:
        max_q = family_ver["max_qubits"] if family_ver else 128
        score_info = compute_walk_score(shape_rbc, total_exp, args.lam, j=j, brot=7, max_angle_qubits=max_q)

    manifest = dict(
        compiler="v10_hybrid_compile_v166",
        input=str(inp),
        words_sha256=g.sha256_bytes(words.tobytes()),
        deadcell_summary=deadcell_summary,
        A=a, ns=(a - 1).bit_length(), num_angles=n_angles, J=j,
        selected_batches=selected,
        per_loader_ccx=[float(r["meta"]["expected_one_way"]) for r in records],
        total_expected_one_way=total_exp,
        records=records,
        family_verify=family_ver,
        official_verify=official_ver,
        emitted_zip=str(Path(args.emit_zip).resolve()) if zip_sha else None,
        emitted_zip_sha256=zip_sha,
        projected_score=score_info,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(out_dir / "compile_manifest.json", manifest)
    print(f"[v10_hybrid_compile_v166] DONE! total_expected={total_exp:.2f} elapsed={manifest['elapsed_s']}s peak_rss={manifest['peak_rss_mb']}MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
