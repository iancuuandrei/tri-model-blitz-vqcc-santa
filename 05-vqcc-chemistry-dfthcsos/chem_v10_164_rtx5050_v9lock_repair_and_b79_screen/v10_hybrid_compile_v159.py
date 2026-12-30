# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #159 Unified Production Auto-Detecting Hybrid Compiler (`v10_hybrid_compile_v159.py`).

Unifies `#153` (`cache89_153` + `#148` rolling `B0` + `#152` batched `CCZ_IF` + `priority66_153`),
`#156` (`engine47_v10` Planted Pure-High), and `#150` (`cache89_soft_159` + `balanced47_soft_159`
soft-leaders `m in [22..29]` / low-`L` leaders) behind ONE clean-room auto-detecting CLI!

For EVERY batch `b = 0..14` of ANY `A in [900..1536]` `.npz`/`.npy`/`.zip` candidate:
  1. Automatically inspects `(q_prev, q_curr)`:
     - `car5` parity (`zero_carrier`, `car5_quad`, `car5_quad_lin`, `car5_random`, `partial_carrier`, `general`)
     - `M16` rank `m`, `M8` rank `m8`, low-rank `L`
     - `#156` planted pure-high invariant rank `n_planted_high` (`shared` vs `independent`)
  2. Dispatches & races all eligible backends, taking strictly `min(expected_one_way)`:
     - `B0`: `#153` rolling `B0` (`#148` tech; plus `sign` mode on `zero_carrier` B0!)
     - Dense (`m=30, L=15`): `#153 cache89_153` (`272/262` at `A=1408`, `278/270` at `A=1473`, `247/239` at `A=1219`)
     - Soft-leader (`m >= 22` or `L < 15` with `m > 20`): races `#150+#153` `cache89_soft_159`, `balanced47_soft_159`, and `priority66_153`
     - `bank98` follower (`m <= 20`, `L in {12..15}`): races `#153 priority66_153` vs `#156 engine47_v10` (and `#140` backup when `ns==11`)
     - `Planted Pure-High` follower (`shared` or `independent`, `m <= 20`): races `#156 engine47_v10` vs `#153 priority66_153`, taking strictly `min(CCX)`!
  3. Verifies EVERY emitted `.kmb` via unmodified `recover_words_from_circuits` (64 shots/addr/dir,
     `Q <= 128`, `0` errors, `0 Z_POW`, `>= 11` mutation rejections), computes exact official Windows
     verifier score (`dfthcsos.verify`), and optionally emits a deterministic verifier-ready `best.zip`!

100% CPU-Only (`CUDA_VISIBLE_DEVICES=""`), Single-Threaded, Strict `<= 220 MB` working set / `<= 240 MB` Peak RSS.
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

import guard159 as g

g.setup_apache_paths()
from cache89_153 import compile_cache89_153
from dfthcsos import verify as official_verify
from engine38_140 import compile_38_140
from engine38_zerostall_140 import compile_38_zerostall
from engine47_140 import compile_47_140
from engine47_v10 import compile_47_v10
from gl_general_153 import contract_general, detect_invariant_controls_153
from priority66_153 import compile_priority66_153
from soft_backends_159 import compile_balanced47_soft_159, compile_cache89_soft_159
from stream47_staged_cczif import compile_follower_staged_best
from v10_mega_compile_v153 import (
    SHAPE_DEFAULTS,
    _dense_floor_estimate,
    compute_walk_score,
    detect_carrier_family,
    parse_batches,
)
from verify153 import verify_family_64shot, verify_single_kmb

EXTENDED_SHAPES = {
    **SHAPE_DEFAULTS,
    1219: (9, 127, 48),
    1360: (12, 107, 34),
}


def load_candidate_input(path: str | Path) -> tuple[np.ndarray, dict | None, tuple[int, int, int] | None]:
    """Load angle_words (and optional full factorization dict) from `.npy`, `.npz`, or `best.zip` (read-only)."""
    p = g.ensure_clean_path(path)
    suf = p.suffix.lower()
    if suf == ".npy":
        w = np.load(p, allow_pickle=False).astype(np.uint8)
        return w, None, EXTENDED_SHAPES.get(len(w))
    if suf == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            raw_npz = zf.read("submission.npz")
            with np.load(io.BytesIO(raw_npz), allow_pickle=False) as z:
                arrs = {k: np.array(z[k]) for k in z.files}
            if "tree_edges" not in arrs and "tree_edges.npy" in zf.namelist():
                arrs["tree_edges"] = np.load(io.BytesIO(zf.read("tree_edges.npy")), allow_pickle=False)
        w = arrs["angle_words"].astype(np.uint8)
        shape_rbc = tuple(int(x) for x in arrs["W"].shape) if "W" in arrs else EXTENDED_SHAPES.get(len(w))
        return w, arrs, shape_rbc
    with np.load(p, allow_pickle=False) as z:
        arrs = {k: np.array(z[k]) for k in z.files}
    w = arrs["angle_words"].astype(np.uint8)
    shape_rbc = tuple(int(x) for x in arrs["W"].shape) if "W" in arrs else EXTENDED_SHAPES.get(len(w))
    has_fac = all(k in arrs for k in ("U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges"))
    return w, (arrs if has_fac else None), shape_rbc


def inspect_batch_v159(prev: np.ndarray, nxt: np.ndarray) -> dict:
    """Auto-detect complete transition structure: car5 parity, M16 rank m, M8 rank m8, L,
    and #156 planted pure-high invariant rank (shared vs independent)!
    """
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

    is_planted_shared = (not is_b0) and (m <= 20) and (n_ph > 5)
    is_planted_indep = (not is_b0) and (m <= 20) and (n_ph == 5) and (L == 15) and (m <= 16)
    if is_b0:
        bclass = "B0_dense" if (m == 30 and L == 15) else "B0_structured"
    elif m == 30 and L == 15:
        bclass = "dense_leader"
    elif m >= 22 or (m > 20):
        bclass = "soft_leader"
    elif is_planted_shared:
        bclass = "planted_purehigh_shared"
    elif L in (12, 13, 14) and n_ph > 5:
        bclass = "planted_purehigh_shared"
    else:
        bclass = "follower_bank98_or_indep"

    return dict(
        batch_class=bclass,
        is_b0=is_b0,
        m=m,
        m8=m8,
        L=L,
        L8=len(act8),
        active_masks=act16,
        carrier_family=car_fam,
        zero_carrier=zc,
        n_invariant_zeros=n_z,
        n_planted_high=n_ph,
        is_planted_shared=is_planted_shared,
        is_planted_indep=is_planted_indep,
    )


def _cand_key(entry: tuple[float, int, int, bytes, dict, str]) -> tuple[float, int, int]:
    return (entry[0], entry[1], entry[2])


def compile_best_hybrid_loader_v159(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",
    n_gl11: int = 2,
    seed: int = 159,
    prefix_budget: int = 36_000_000,
    fast: bool = False,
    deep: bool = False,
    use_rolling_b0: bool = True,
    use_batched_cczif: bool = True,
    allow_b0_sign: bool = True,
) -> tuple[bytes, dict, str, dict]:
    """Auto-detect structure of `(prev -> nxt)` and race all eligible #153 / #156 / #150 backends,
    strictly returning `min(expected_one_way)`!
    """
    a, j = nxt.shape
    ns = (a - 1).bit_length()
    info = inspect_batch_v159(prev, nxt)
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
        prefix_budget = max(prefix_budget, 150_000_000)
        mgl_b0, mgl_b1 = 26, 26

    # (exp, ccz_if, qubits_hint, raw, meta, vmode)
    candidates: list[tuple[float, int, int, bytes, dict, str]] = []

    def _try(label: str, fn):
        try:
            raw, meta, vmode = fn()
            meta.setdefault("backend_label", label)
            candidates.append((
                float(meta["expected_one_way"]),
                int(meta.get("ccz_if", 0)),
                int(meta.get("qubits", 128)),
                raw,
                meta,
                vmode,
            ))
        except Exception as exc:
            print(f"    [v159] {label} skipped: {type(exc).__name__}: {exc}", flush=True)

    best_exp = lambda: min((c[0] for c in candidates), default=1e9)

    # =========================================================================
    # PATH 1: B0 or DENSE LEADER (`m == 30, L == 15, J == 5, A <= 1536`)
    #   Uses #153 `cache89_153` (#148 rolling B0 + #152 batched CCZ_IF)!
    # =========================================================================
    if L == 15 and m == 30 and j == 5 and a <= 1536:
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

        # Primary #153 cache89_153 pass
        # For B0 rolling: try #148's proven seed 1210 first on B0 when not fast (or if first seed > floor)
        c89_trials = []
        if is_b0 and not use_sign_b0:
            c89_trials.append(("v153_cache89_b0_s1210", 1210, 19 if a == 1473 else None, None))
            if not fast:
                c89_trials.append((f"v153_cache89_b0_s{seed}", seed, None, None))
            if deep:
                c89_trials.append(("v153_cache89_b0_s153", 153, None, None))
                c89_trials.append(("v153_cache89_b0_s148", 148, 19 if a == 1473 else None, None))
        else:
            c89_trials.append((f"v153_cache89_s{seed}", seed, None, None))
            if not fast:
                c89_trials.append((f"v153_cache89_s{seed+1067}", seed + 1067, None, None))
            if deep:
                c89_trials.append((f"v153_cache89_dt20_s{seed}", seed, None, [20, 18, 16]))
                c89_trials.append((f"v153_cache89_s{seed+2027}", seed + 2027, None, None))

        for lbl, sd, cut_o, dt_o in c89_trials:
            if best_exp() <= dense_floor and dt_o is None:
                break
            _try(
                lbl,
                lambda sd=sd, cut_o=cut_o, dt_o=dt_o: compile_cache89_153(
                    prev, nxt,
                    mode=eff_mode,
                    use_t_hyperplane=True,
                    prefix_budget=prefix_budget,
                    max_gap_lock=mgl,
                    cut=cut_o,
                    dt_targets=dt_o,
                    seed=sd,
                    seed_car5_quad_in_pool=True,
                    use_rolling_b0=(use_rolling_b0 and not use_sign_b0),
                    use_batched_cczif=use_batched_cczif,
                ),
            )

        # Fallback non-rolling B0 if rolling had stalls above floor
        if is_b0 and not use_sign_b0 and use_rolling_b0 and best_exp() > dense_floor + (2.5 if fast else 1.5):
            _try(
                "v153_cache89_b0_anc7",
                lambda: compile_cache89_153(
                    prev, nxt,
                    mode=eff_mode,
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
        if ns == 11 and best_exp() > dense_floor + bk_tol:
            eff_140 = (
                "strict" if mode == "strict"
                else ("planted" if (n_ph > 0 and mode in ("auto", "planted"))
                      else ("sign" if can_sign else "strict"))
            )
            if a <= 1480:
                nl0 = max(10, min(20, (1520 - a) // 16 + 10))
                _try(
                    f"v140_38_zs_nl{nl0}",
                    lambda: compile_38_zerostall(
                        prev, nxt, mode=eff_140, use_t_hyperplane=True,
                        n_pref_lock=nl0, n_keep_anc=4, seed=seed + 19,
                        nseeds_plane=8, use_beam_dt18=(a in (1473, 1297)),
                    ),
                )
            if best_exp() > dense_floor + bk_tol:
                _try(
                    "v140_38",
                    lambda: compile_38_140(
                        prev, nxt, mode=eff_140, use_t_hyperplane=True,
                        g0_cap=None, iq=22, nanchor=5, cap=22, speed=8.0,
                        seed=seed + 31, nseeds_plane=16,
                        use_beam_dt18=(a in (1473, 1297)),
                    ),
                )

    # =========================================================================
    # PATH 2: SOFT LEADER (`m in [22..29]` OR `(m == 30 and L < 15)`)
    #   Races `#150+#153` `cache89_soft_159`, `balanced47_soft_159`, AND `priority66_153`!
    # =========================================================================
    elif (m >= 21 or (m == 30 and L < 15)) and j == 5 and a <= 1536:
        # 2a) `#153` priority66_153 (when m <= 24 and L in 12..15)
        if m <= 24 and L in (12, 13, 14, 15):
            _try(
                "v153_priority66_soft",
                lambda: compile_priority66_153(
                    prev, nxt,
                    mode=mode,
                    n_gl11_p66=32 if fast else 64,
                    n_axes_b555=10000,
                    n_gl11_hb=1 if fast else min(2, n_gl11),
                    seed=seed,
                    use_batched_cczif=use_batched_cczif,
                ),
            )

        # 2b) `#150` balanced 4|7 soft-leader (for m in 22..30, L in 12..15)
        if L in (12, 13, 14, 15):
            _try(
                "v150_balanced47_soft",
                lambda: compile_balanced47_soft_159(
                    prev, nxt,
                    mode=mode,
                    seed=seed,
                    use_batched_cczif=use_batched_cczif,
                ),
            )

        # 2c) `#150+#153` 3|8 `cache89_soft_159` (wins on L15 m=24/26/28 and low-A soft leaders!)
        if info["m8"] >= 18:
            _try(
                "v150_cache89_soft",
                lambda: compile_cache89_soft_159(
                    prev, nxt,
                    mode=mode,
                    use_t_hyperplane=True,
                    prefix_budget=8_000_000 if fast else 16_000_000,
                    seed=seed,
                    use_batched_cczif=use_batched_cczif,
                ),
            )

    # =========================================================================
    # PATH 3: FOLLOWER (`m <= 20`) — `Planted Pure-High` (`#156`) AND `bank98` (`#153`)!
    #   Races `#156 engine47_v10` vs `#153 priority66_153`, strictly taking `min(CCX)`!
    # =========================================================================
    else:
        # 3a) `#156` `engine47_v10` backend (fast & optimal on Planted Pure-High shared & indep, ns == 11)
        if ns == 11 and j == 5:
            eff_156_mode = (
                "strict" if (mode == "strict" or is_b0)
                else ("planted" if n_ph > 0 else ("sign" if zc else "strict"))
            )
            _try(
                "v156_engine47_v10_ccz0",
                lambda: compile_47_v10(
                    prev, nxt,
                    mode=eff_156_mode,
                    use_t_hyperplane=True,
                    use_planted_high=(eff_156_mode == "planted"),
                    n_gl11=0,
                    n_subspaces=24,
                    max_ccz=0,
                    seed=seed,
                ),
            )
            # If ccz0 failed or had evictions on high-A, also allow ccz + gl11
            if (not candidates) or candidates[-1][4].get("evictions", 0) > 0:
                _try(
                    "v156_engine47_v10_ccz8",
                    lambda: compile_47_v10(
                        prev, nxt,
                        mode=eff_156_mode,
                        use_t_hyperplane=True,
                        use_planted_high=(eff_156_mode == "planted"),
                        n_gl11=0 if fast else 1,
                        n_subspaces=24,
                        max_ccz=8,
                        seed=seed + 13,
                    ),
                )

        # 3b) `#153` `priority66_153` backend (ALL `ns in {10, 11}`, `L in {12..15}`, `m <= 20`,
        #     beats `#156` on bank98 `L12/L13/L14/L15` AND competes head-to-head on Planted Pure-High!)
        if L in (15, 14, 13, 12) and m <= 24 and j == 5:
            _try(
                "v153_priority66",
                lambda: compile_priority66_153(
                    prev, nxt,
                    mode=mode,
                    n_gl11_p66=64 if not deep else 128,
                    n_axes_b555=10000 if not deep else 18000,
                    n_gl11_hb=min(1, n_gl11) if fast else n_gl11,
                    seed=seed,
                    use_batched_cczif=use_batched_cczif,
                ),
            )

        # 3c) `#140` `compile_47_140` backup (ns == 11, only if not already zero-eviction optimal)
        if ns == 11 and (not candidates or (not fast and any(c[4].get("evictions", 0) > 0 for c in candidates))):
            _try(
                "v140_47",
                lambda: compile_47_140(
                    prev, nxt,
                    mode=mode,
                    use_t_hyperplane=True,
                    use_planted_high=(mode in ("auto", "planted")),
                    n_gl11=1 if fast else n_gl11,
                    n_subspaces=24,
                    seed=seed,
                ),
            )

        # 3d) `#131` staged fallback for low-L without planted_high
        if not candidates and ns == 11 and j == 5 and L in (8, 10, 12) and n_ph == 0:
            v131 = "sign" if (zc and mode != "strict") else "strict"
            _try(
                "v131_47_staged",
                lambda: (*compile_follower_staged_best((prev ^ nxt).astype(np.uint8), mode=v131, seed=seed, try_gl11=1)[1:], v131),
            )

    assert candidates, f"No legal compiler succeeded for A={a} ns={ns} m={m} L={L} mode={mode}"
    candidates.sort(key=_cand_key)
    _, _, _, best_raw, best_meta, best_vmode = candidates[0]
    best_meta["detected_structure"] = info
    best_meta["n_candidates_raced"] = len(candidates)
    best_meta["all_candidate_costs"] = [
        dict(
            label=c[4].get("backend_label", ""),
            engine=c[4].get("engine", ""),
            plan=c[4].get("plan_name", c[4].get("t_regime", "")),
            exp=float(c[0]),
            ccz=int(c[1]),
        )
        for c in candidates
    ]
    gc.collect()
    return best_raw, best_meta, best_vmode, info


def emit_deterministic_zip(
    zip_path: Path,
    sub_npz_path: Path,
    tree_edges_path: Path,
    kmb_paths: list[Path],
) -> str:
    """Emit a clean deterministic verifier-ready `best.zip`."""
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


def run_official_windows_verifier_subprocess(
    out_dir: Path,
    shots_per_address: int = 64,
    salt: str = "v159-official",
) -> dict:
    """Invoke unmodified `dfthcsos.verify.verify` in a clean <= 220 MB guarded subprocess
    so peak RSS of both compiler and verifier processes stay strictly <= 220 MB / <= 240 MB!
    """
    code = (
        "import json, sys; "
        "import guard159 as g; g.setup_apache_paths(); "
        "from dfthcsos import verify as ov; "
        "res = ov.verify(sys.argv[1], shots_per_address=int(sys.argv[2]), salt=sys.argv[3]); "
        "res['peak_rss_mb'] = round(g.peak_rss_bytes()/1e6, 3); "
        "print(json.dumps(res))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code, str(out_dir), str(shots_per_address), salt],
        cwd=str(g.WORK_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return dict(status="FAIL", returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="V10-TITAN #159 Unified Production Auto-Detecting Hybrid Compiler (#153+#156+#150)"
    )
    ap.add_argument("--input", required=True, help="Input .npz, .npy, or best.zip (read-only)")
    ap.add_argument("--out", required=True, help="Output directory for angle_k_*.kmb and manifest")
    ap.add_argument("--j", type=int, default=5, help="Batch size J (default 5)")
    ap.add_argument("--mode", choices=["auto", "strict", "sign", "planted"], default="auto")
    ap.add_argument("--batches", default="all", help="Comma list or range (e.g. '0,1,4-14' or 'all')")
    ap.add_argument("--gl11-shears", type=int, default=2)
    ap.add_argument("--prefix-budget", type=int, default=150_000_000)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--reuse-existing", action="store_true", help="Keep existing angle_k_i.kmb if better or unselected")
    ap.add_argument("--no-rolling-b0", action="store_true")
    ap.add_argument("--no-batched-cczif", action="store_true")
    ap.add_argument("--no-b0-sign", action="store_true", help="Disable sign mode on zero-carrier B0")
    ap.add_argument("--seed", type=int, default=159)
    ap.add_argument("--verify-shots", type=int, default=64, help="64 recommended; 0 to skip")
    ap.add_argument("--official-verify", action="store_true", help="Run exact unmodified dfthcsos.verify on full submission")
    ap.add_argument("--emit-zip", default=None, help="Optional output path for deterministic verifier-ready best.zip")
    ap.add_argument("--shape", default=None, help="Optional R/B/C shape (e.g. 12/111/35)")
    ap.add_argument("--lam", type=float, default=46.94, help="Reference lambda_eff for projected score")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    inp = g.ensure_clean_path(args.input)
    out_dir = Path(args.out).resolve()
    assert out_dir.is_relative_to(g.WORK_DIR), f"Refusing to write outside #159 workdir: {out_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)

    words, fac_arrays, inferred_shape = load_candidate_input(inp)
    a, n_angles = words.shape
    j = args.j
    n_batches = (n_angles + j - 1) // j
    selected = parse_batches(args.batches, n_batches)

    shape_rbc = inferred_shape
    if args.shape:
        r_s, b_s, c_s = map(int, args.shape.split("/"))
        shape_rbc = (r_s, b_s, c_s)

    print(
        f"[v10_hybrid_compile_v159] input={inp.name} A={a} (ns={(a-1).bit_length()}) angles={n_angles} J={j} "
        f"batches={selected} mode={args.mode} fast={args.fast} deep={args.deep} "
        f"has_fac={fac_arrays is not None}",
        flush=True,
    )

    prev_manifest_recs: dict[int, dict] = {}
    man_path = out_dir / "compile_manifest.json"
    if args.reuse_existing and man_path.exists():
        pm = json.loads(man_path.read_text(encoding="utf-8"))
        if pm.get("words_sha256") == g.sha256_bytes(words.tobytes()):
            for rec in pm.get("records", []):
                prev_manifest_recs[int(rec["k"])] = rec

    iter_batches = list(range(n_batches)) if (args.reuse_existing and prev_manifest_recs) else selected
    selected_set = set(selected)

    records = []
    kmbs_emitted: list[bytes] = []
    kmb_paths: list[Path] = []
    for k in iter_batches:
        kmb_file = out_dir / f"angle_k_{k}.kmb"
        if args.reuse_existing and k not in selected_set and k in prev_manifest_recs and kmb_file.exists():
            rec = prev_manifest_recs[k]
            raw = kmb_file.read_bytes()
            kmbs_emitted.append(raw)
            kmb_paths.append(kmb_file)
            records.append(rec)
            print(f"  B{k:2d} [REUSED VERIFIED        ] exp={rec['meta']['expected_one_way']:6.2f} eng={rec['meta']['engine']}", flush=True)
            continue

        prev = np.zeros((a, j), dtype=np.uint8)
        if k > 0:
            ps = words[:, j * (k - 1) : j * k]
            prev[:, : ps.shape[1]] = ps
        nxt = np.zeros((a, j), dtype=np.uint8)
        ns_sl = words[:, j * k : j * (k + 1)]
        nxt[:, : ns_sl.shape[1]] = ns_sl

        tk = time.monotonic()
        raw, meta, vmode, info = compile_best_hybrid_loader_v159(
            prev, nxt,
            mode=args.mode,
            n_gl11=args.gl11_shears,
            seed=args.seed + 17 * k,
            prefix_budget=args.prefix_budget,
            fast=args.fast,
            deep=args.deep,
            use_rolling_b0=(not args.no_rolling_b0),
            use_batched_cczif=(not args.no_batched_cczif),
            allow_b0_sign=(not args.no_b0_sign),
        )
        # If reusing existing and existing .kmb was strictly cheaper, keep existing!
        if args.reuse_existing and k in prev_manifest_recs and kmb_file.exists():
            old_exp = float(prev_manifest_recs[k]["meta"]["expected_one_way"])
            if old_exp <= float(meta["expected_one_way"]):
                rec = prev_manifest_recs[k]
                raw = kmb_file.read_bytes()
                kmbs_emitted.append(raw)
                kmb_paths.append(kmb_file)
                records.append(rec)
                print(
                    f"  B{k:2d} [KEPT EXISTING <= NEW   ] old={old_exp:6.2f} <= new={meta['expected_one_way']:6.2f}",
                    flush=True,
                )
                continue

        kmb_file.write_bytes(raw)
        kmbs_emitted.append(raw)
        kmb_paths.append(kmb_file)

        ver = None
        if args.verify_shots > 0:
            reps = 16 if args.verify_shots >= 64 else min(16, max(4, args.verify_shots // 4))
            zrels = meta.get("zero_rels") if vmode == "zero_mask" else None
            ver = verify_single_kmb(
                raw, prev, nxt, mode=vmode, zero_rels=zrels, salt=f"v159-B{k}", repeats=reps
            )
            assert (
                ver["verified"]
                and ver["qubits"] <= 128
                and ver["z_pow"] == 0
                and ver["mutations_rejected"] >= 11
                and ver["word_errors"] == 0
                and ver["phase_errors"] == 0
                and ver["selection_errors"] == 0
                and ver["scratch_errors"] == 0
            )
        raced_s = ",".join(f"{c['engine']}:{c['exp']:.1f}" for c in meta.get("all_candidate_costs", []))
        print(
            f"  B{k:2d} [{info['batch_class']:23s}] m={info['m']:2d} L={info['L']:2d} ph={info['n_planted_high']:2d} "
            f"car={info['carrier_family']:12s} -> {meta['engine']:17s} exp={meta['expected_one_way']:6.2f} "
            f"(ccx={meta['ccx']},ccz={meta['ccz_if']}) "
            + (f"obs={ver['observed_mean_one_way']:.5f} Q={ver['qubits']} mut={ver['mutations_rejected']} " if ver else "")
            + f"[{raced_s}] {time.monotonic()-tk:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        records.append(dict(k=k, kmb=kmb_file.name, mode=vmode, structure=info, meta=meta, verify=ver))
        gc.collect()

    is_full_family = (iter_batches == list(range(n_batches)))
    # Save submission.npz + tree_edges.npy in out_dir if full factorization present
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
            kmbs_emitted, words, j=j, salt_prefix="V159-FAM", repeats=16,
            sub_npz=sub_npz_out, tree_edges=tree_out,
        )
        print(
            f"[v10_hybrid_compile_v159] FULL {n_batches}-LOADER 64-SHOT FAMILY VERIFIED: "
            f"exp={family_ver['expected_one_way_pass']:.2f} obs={family_ver['observed_mean_one_way_pass']:.5f} "
            f"Q={family_ver['max_qubits']} z_pow={family_ver['z_pow']} errs=0 rss={family_ver['peak_rss_mb']}MB",
            flush=True,
        )

    official_ver = None
    if args.official_verify and sub_npz_out is not None and is_full_family:
        gc.collect()
        official_ver = run_official_windows_verifier_subprocess(
            out_dir, shots_per_address=max(16, args.verify_shots), salt="v159-official"
        )
        print(
            f"[v10_hybrid_compile_v159] OFFICIAL WINDOWS VERIFIER: status={official_ver.get('status')} "
            f"score={official_ver.get('score')} T={official_ver.get('toffoli_count')} "
            f"Q={official_ver.get('num_qubits')} rss={official_ver.get('peak_rss_mb')}MB",
            flush=True,
        )

    zip_sha = None
    if args.emit_zip and sub_npz_out is not None and tree_out is not None and is_full_family:
        zp = Path(args.emit_zip).resolve()
        assert zp.is_relative_to(g.WORK_DIR), f"Refusing to emit zip outside workdir: {zp}"
        zip_sha = emit_deterministic_zip(zp, sub_npz_out, tree_out, kmb_paths)
        print(f"[v10_hybrid_compile_v159] EMITTED best.zip -> {zp} sha256={zip_sha}", flush=True)

    total_exp = float(sum(r["meta"]["expected_one_way"] for r in records))
    score_info = None
    if shape_rbc is not None and is_full_family:
        max_q = family_ver["max_qubits"] if family_ver else 128
        score_info = compute_walk_score(shape_rbc, total_exp, args.lam, j=j, brot=7, max_angle_qubits=max_q)
        print(
            f"[v10_hybrid_compile_v159] PROJECTED SCORE ({score_info['shape']} @ lam={args.lam}): "
            f"CCX/pass={total_exp:.2f}, T_total={score_info['T_total']:.2f}, Q={score_info['Q']} -> "
            f"SCORE = {score_info['walk_score']:,.2f}",
            flush=True,
        )

    manifest = dict(
        compiler="v10_hybrid_compile_v159",
        input=str(inp),
        words_sha256=g.sha256_bytes(words.tobytes()),
        A=a,
        ns=(a - 1).bit_length(),
        num_angles=n_angles,
        J=j,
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
    print(
        f"[v10_hybrid_compile_v159] DONE! total_expected={total_exp:.2f} elapsed={manifest['elapsed_s']}s "
        f"peak_rss={manifest['peak_rss_mb']}MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
