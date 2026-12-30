# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #131 Track 3: Unified Morning Compiler CLI (mega_compile.py).

Takes ANY clean-room Apache-2.0 `.npz` with `angle_words` (A in 1025..2048,
including 1473, 1501, 1588, 1714), automatically selects the cheapest legal
engine per loader across:
  1) stream38_cczif (3|8 sign_high with 0-CCX HMR sign_restore + Multi-CCZ_IF + GL(11,2))
  2) stream47_staged_cczif (4|7 closed-subalgebra 4+8/8+4, 9+3_cczif, 10_global, 12_global + GL(11,2))
  3) stream47_hybrid_cczif (4|7 Window131 + 201-write 555 + stage perms + Multi-CCZ_IF + GL(11,2))
writes `angle_k_0..{K-1}.kmb`, and runs official unmodified
`dfthcsos.scoreinfra.circuits.recover_words_from_circuits` verification!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from guard131 import (
    WORK_DIR,
    ensure_clean_path,
    peak_rss_bytes,
    safe_dump_json,
    setup_apache_paths,
)

setup_apache_paths()
from gl11_shears import sample_bt_shear
from stream38_cczif import compile_38_cczif
from stream47_cczif import contract
from stream47_hybrid_cczif import compile_47_hybrid_cczif
from stream47_staged_cczif import compile_follower_staged_best
from verify131 import signok, verify_full_family_64shot, verify_single_kmb


def compile_best_loader(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",
    n_gl11: int = 2,
    speed38: float = 4.0,
    seed: int = 131,
    try_38_for_large_a: bool = False,
) -> tuple[bytes, dict, str]:
    """Select and compile the cheapest legal KMB for a single transition prev -> nxt."""
    delta = (prev ^ nxt).astype(np.uint8)
    a, j = delta.shape
    model = contract(delta)
    r = len(model[1])
    L = model[4]
    can_sign = signok(prev) and signok(nxt) and signok(delta)
    if mode == "auto":
        vmode = "sign" if can_sign else "strict"
    elif mode == "sign":
        assert can_sign, "Requested --mode sign, but words do not satisfy bit6 == bit5"
        vmode = "sign"
    else:
        vmode = "strict"

    borrow = vmode == "sign"
    candidates: list[tuple[float, bytes, dict]] = []

    def _try(label: str, fn):
        try:
            raw, meta = fn()
            candidates.append((float(meta["expected_one_way"]), raw, meta))
        except Exception as exc:
            print(f"    [mega] {label} skipped: {type(exc).__name__}: {exc}", flush=True)

    # 1) Dense leaders (r >= 24, L == 15): 3|8 dominates for A <= 1650; 4|7 hybrid dominates for A > 1650!
    if r >= 24 and L == 15 and j == 5:
        if a <= 1650 or try_38_for_large_a:
            m38 = "sign_high" if borrow else "strict"
            cap38 = 20 if borrow else 21
            _try(
                f"3|8_{m38}_id",
                lambda: compile_38_cczif(
                    delta, mode=m38, borrow_count=5 if borrow else 0,
                    nanchor=4, seed=seed, speed=speed38, cap=cap38, locksize=12, max_ccz=8,
                ),
            )
            rng38 = np.random.default_rng(seed + 3800)
            for si in range(n_gl11):
                M, c = sample_bt_shear(a, 3, rng38, mix_low=True)
                _try(
                    f"3|8_{m38}_gl11_{si}",
                    lambda M=M, c=c, si=si: compile_38_cczif(
                        delta, mode=m38, borrow_count=5 if borrow else 0,
                        nanchor=4, seed=seed + 37 * (si + 1), speed=speed38, cap=cap38,
                        locksize=12, max_ccz=8, gl11_M=M, gl11_c=c,
                    ),
                )
        # Always also check 4|7 hybrid for A > 1650 or as fallback if 3|8 failed!
        if a > 1650 or not candidates:
            _try(
                "4|7_hybrid",
                lambda: compile_47_hybrid_cczif(delta, borrow=borrow, seed=seed, n_gl11=n_gl11, max_ccz=8),
            )
    else:
        # 2) Followers / sparse / reduced-rank loaders: race stream47_staged_cczif vs stream47_hybrid_cczif!
        _try(
            "4|7_staged",
            lambda: compile_follower_staged_best(delta, mode=vmode, seed=seed, try_gl11=n_gl11)[1:],
        )
        _try(
            "4|7_hybrid",
            lambda: compile_47_hybrid_cczif(delta, borrow=borrow, seed=seed, n_gl11=min(1, n_gl11), max_ccz=8),
        )

    assert candidates, f"No legal compiler succeeded for A={a} r={r} L={L} mode={vmode}"
    candidates.sort(key=lambda t: t[0])
    _, best_raw, best_meta = candidates[0]
    best_meta["n_candidates_tested"] = len(candidates)
    best_meta["all_candidate_costs"] = [(m["engine"], m.get("plan_name", m.get("mode", "")), c) for c, _, m in candidates]
    return best_raw, best_meta, vmode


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
    ap = argparse.ArgumentParser(description="V10-TITAN #131 Unified Morning Compiler (mega_compile.py)")
    ap.add_argument("--npz", required=True, help="Input .npz containing `angle_words` (A, N-1)")
    ap.add_argument("--out", required=True, help="Output directory for angle_k_*.kmb and manifest")
    ap.add_argument("--j", type=int, default=5, help="Batch size J (default 5)")
    ap.add_argument("--mode", choices=["auto", "strict", "sign"], default="auto")
    ap.add_argument("--batches", default="all", help="Comma list or range (e.g. '0,1,14' or 'all')")
    ap.add_argument("--gl11-shears", type=int, default=1, help="Number of 0-CCX GL(11,2) shears per loader")
    ap.add_argument("--speed38", type=float, default=4.0, help="Steering speed for 3|8 engine")
    ap.add_argument("--seed", type=int, default=131)
    ap.add_argument("--verify-shots", type=int, default=64, help="Shots/address/direction (must divide 64, e.g. 64 or 16; 0 to skip)")
    ap.add_argument("--sub-npz", default=None, help="Optional submission.npz for official submission_sha256")
    ap.add_argument("--tree-edges", default=None, help="Optional tree_edges.npy for official submission_sha256")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    inp = ensure_clean_path(args.npz)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(inp, allow_pickle=False) as z:
        words = z["angle_words"].astype(np.uint8)
    a, n_angles = words.shape
    j = args.j
    n_batches = (n_angles + j - 1) // j
    selected = parse_batches(args.batches, n_batches)

    print(
        f"[mega_compile] input={inp.name} A={a} angles={n_angles} J={j} batches={selected} "
        f"mode={args.mode} gl11={args.gl11_shears}",
        flush=True,
    )

    records = []
    for k in selected:
        prev = np.zeros((a, j), dtype=np.uint8)
        if k > 0:
            ps = words[:, j * (k - 1) : j * k]
            prev[:, : ps.shape[1]] = ps
        nxt = np.zeros((a, j), dtype=np.uint8)
        ns = words[:, j * k : j * (k + 1)]
        nxt[:, : ns.shape[1]] = ns

        tk = time.monotonic()
        raw, meta, vmode = compile_best_loader(
            prev, nxt, mode=args.mode, n_gl11=args.gl11_shears, speed38=args.speed38, seed=args.seed + 17 * k
        )
        kmb_file = out_dir / f"angle_k_{k}.kmb"
        kmb_file.write_bytes(raw)

        ver = None
        if args.verify_shots > 0:
            reps = 16 if args.verify_shots >= 64 else min(16, max(4, args.verify_shots // 4))
            ver = verify_single_kmb(raw, prev, nxt, mode=vmode, salt=f"mega131-B{k}", repeats=reps)
        print(
            f"  B{k:2d}: engine={meta['engine']:22s} mode={vmode:6s} exp={meta['expected_one_way']:5.1f} "
            f"(ccx={meta['ccx']}, ccz={meta['ccz_if']}) "
            + (f"obs={ver['observed_mean_one_way']:.5f} mut={ver['mutations_rejected']} " if ver else "")
            + f"{time.monotonic()-tk:.1f}s rss={peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        records.append(dict(k=k, kmb=kmb_file.name, mode=vmode, meta=meta, verify=ver))

    family_ver = None
    if selected == list(range(n_batches)) and args.verify_shots > 0:
        sub_p = ensure_clean_path(args.sub_npz) if args.sub_npz else None
        te_p = ensure_clean_path(args.tree_edges) if args.tree_edges else None
        family_ver = verify_full_family_64shot(
            out_dir, words, j=j, salt_prefix="MEGA131-FAM", repeats=16, sub_npz=sub_p, tree_edges=te_p
        )
        print(
            f"[mega_compile] FULL 15-LOADER 64-SHOT VERIFIED: "
            f"exp={family_ver['expected_one_way_pass']:.1f} obs={family_ver['observed_mean_one_way_pass']:.5f} "
            f"Q={family_ver['max_qubits']} rss={family_ver['peak_rss_mb']}MB",
            flush=True,
        )

    manifest = dict(
        input=str(inp),
        A=a,
        num_angles=n_angles,
        J=j,
        selected_batches=selected,
        total_expected_one_way=float(sum(r["meta"]["expected_one_way"] for r in records)),
        records=records,
        family_verify=family_ver,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    safe_dump_json(out_dir / "compile_manifest.json", manifest)
    print(f"[mega_compile] DONE! total_expected={manifest['total_expected_one_way']:.1f} peak_rss={manifest['peak_rss_mb']}MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
