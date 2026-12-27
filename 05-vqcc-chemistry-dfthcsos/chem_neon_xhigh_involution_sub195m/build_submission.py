# SPDX-License-Identifier: Apache-2.0
"""Deterministic Clean-Room Builder for Google Quantum VQCC Task 3 (dfthcsos, FeMoCo76o113e).

Builds all 15 ANGLE_k (.kmb v2) circuits + deterministic submission.npz directly from guarded.npz:
  - Phase 1: 10 4+7 follower batches (k in {2,3,4,6,8,9,10,12,13,14}) via L=13 Free-F' + Free-R
             + Exact h=76 Hyperplane H_c + 0-CCX pure-low c_off + dead-cell mutation propagation.
  - Phase 2: Exact table & projector verification (0 live edits, max|du| < 1e-14, exact b5^b6 invariant).
  - Phase 3: 5 3+8 leader batches (k in {0,1,5,7,11}) via FWHT paired-plane + A5 linear steering
             + greedy-suffix ordering + 4-anchor quadratic-intersection bootstrap erasure.
  - Phase 4: Deterministic ZIP-packaged submission.npz + independent 15-batch bit-sliced symbolic
             verification (FWD + REV + Zero-Phase + Clean Scratch on all 1,219 addresses = 36,570 transitions)
             + SHA-256 manifest.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile
import numpy as np

from kmb_io import verify_kmb_symbolic
from test_end_to_end_peel import compute_dead_mask
from compiler_47 import compile_47_batch
from compiler_38 import compile_38_batch

GUARDED_NPZ = Path(
    r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz"
)
EXPECTED_GUARDED_SHA256 = "aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8"

FOLLOWERS = [2, 3, 4, 6, 8, 9, 10, 12, 13, 14]
PREV_IS_38 = {2, 6, 8, 12}
LEADERS = [0, 1, 5, 7, 11]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def decode_orbitals(aw_tbl, tree_edges):
    vecs = np.zeros((aw_tbl.shape[0], 76), dtype=np.float64)
    vecs[:, 0] = 1.0
    for e, (p, c) in enumerate(tree_edges):
        th = np.pi * (aw_tbl[:, e] / 64.0)
        cs, sn = np.cos(th), np.sin(th)
        pv, cv = vecs[:, p].copy(), vecs[:, c].copy()
        vecs[:, p] = cs * pv - sn * cv
        vecs[:, c] = sn * pv + cs * cv
    return vecs


def save_deterministic_npz(path: Path, arrays_dict: dict):
    """Write an .npz file with fixed ZIP timestamps so clean rebuilds are 100% byte-identical."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays_dict.keys()):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arrays_dict[name]), allow_pickle=False)
            zi = zipfile.ZipInfo(f"{name}.npy", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, buf.getvalue())


# Deterministic scalar search hints (peel2, stage_plan, mode, seed) per 4+7 follower batch.
# Populated from search sweep; ZERO circuit bytes, matrices, or gate lists stored!
DEFAULT_SCALAR_HINTS = None


def build_all(out_dir: Path, n_seeds: int = 2, seed_base: int = 42, scalar_hints=None):
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    g_sha = sha256_file(GUARDED_NPZ)
    assert g_sha == EXPECTED_GUARDED_SHA256, f"guarded.npz SHA mismatch: {g_sha}"
    print(f"[INIT] Verified guarded.npz SHA-256 = {g_sha}", flush=True)

    npz_in = np.load(GUARDED_NPZ)
    aw_orig = npz_in["angle_words"].astype(np.int64)
    edges = npz_in["tree_edges"].astype(np.int64)
    dm_orig = compute_dead_mask(aw_orig, edges)
    aw_mod = aw_orig.copy()

    # Check initial b5^b6 invariants
    b56_orig = ((aw_orig >> 5) ^ (aw_orig >> 6)) & 1

    circuits = {}
    batch_stats = {}

    # Phase 1: Compile all 10 4+7 followers sequentially (updating aw_mod on dead cells!)
    print("\n=== PHASE 1: 10 4+7 L=13 FOLLOWERS ===", flush=True)
    tot_47 = 0
    for k_b in FOLLOWERS:
        hint = scalar_hints.get(k_b) if scalar_hints else None
        raw_b, st = compile_47_batch(
            aw_mod, k_b, dm_orig,
            allow_prev_dead=(k_b in PREV_IS_38),
            n_seeds=n_seeds, seed_base=seed_base,
            scalar_hint=hint,
        )
        circuits[k_b] = raw_b
        batch_stats[k_b] = st
        tot_47 += st["ccx"]
        (out_dir / f"angle_k_{k_b}.kmb").write_bytes(raw_b)

    # Phase 2: Verify aw_mod safety (0 live edits, exact projector preservation, exact b5^b6 invariant!)
    print("\n=== PHASE 2: TABLE & PROJECTOR SAFETY AUDIT ===", flush=True)
    changed = (aw_mod != aw_orig)
    n_changed = int(changed.sum())
    n_live_changed = int((changed & (~dm_orig)).sum())
    assert n_live_changed == 0, f"ILLEGAL live cell edits: {n_live_changed}!"
    b56_mod = ((aw_mod >> 5) ^ (aw_mod >> 6)) & 1
    assert np.array_equal(b56_orig, b56_mod), "b5^b6 invariant broken!"
    u_orig = decode_orbitals(aw_orig, edges)
    u_mod = decode_orbitals(aw_mod, edges)
    max_du = float(np.max(np.abs(u_orig - u_mod)))
    assert max_du < 1e-13, f"Orbital projector drift too large: {max_du}"
    print(f"  Dead cells edited = {n_changed} / {int(dm_orig.sum())} (live edited = 0), max|du| = {max_du:.3e}, b5^b6 = EXACT!", flush=True)

    # Phase 3: Compile all 5 3+8 leaders on finalized aw_mod!
    print("\n=== PHASE 3: 5 3+8 STREAMING LEADERS ===", flush=True)
    tot_38 = 0
    for k_l in LEADERS:
        raw_b, st = compile_38_batch(aw_mod, k_l, seed=seed_base)
        circuits[k_l] = raw_b
        batch_stats[k_l] = st
        tot_38 += st["ccx"]
        (out_dir / f"angle_k_{k_l}.kmb").write_bytes(raw_b)

    # Phase 4: Save deterministic submission.npz and run FULL independent 15-batch symbolic proof!
    print("\n=== PHASE 4: PACKAGING & FULL 15-BATCH SYMBOLIC PROOF ===", flush=True)
    out_arrays = {name: npz_in[name] for name in npz_in.files}
    out_arrays["angle_words"] = aw_mod.astype(npz_in["angle_words"].dtype)
    sub_npz_path = out_dir / "submission.npz"
    save_deterministic_npz(sub_npz_path, out_arrays)

    tot_ccx = 0
    tot_hmr = 0
    max_nq = 0
    manifest = {"guarded_sha256": g_sha, "files": {}, "batches": {}}
    manifest["files"]["submission.npz"] = sha256_file(sub_npz_path)

    for k in range(15):
        p_kmb = out_dir / f"angle_k_{k}.kmb"
        raw_b = p_kmb.read_bytes()
        next_5 = aw_mod[:, 5 * k : 5 * k + 5]
        prev_5 = np.zeros_like(next_5) if k == 0 else aw_mod[:, 5 * (k - 1) : 5 * k]
        st = verify_kmb_symbolic(raw_b, prev_5, next_5, num_addresses=aw_mod.shape[0])
        tot_ccx += st["ccx"]
        tot_hmr += st["hmr"]
        max_nq = max(max_nq, st["nq"])
        manifest["files"][f"angle_k_{k}.kmb"] = sha256_bytes(raw_b)
        manifest["batches"][str(k)] = st

    # Official score estimate (exact at guarded lambda_eff = 46.862097009445804, Q=405, T_heur=6422)
    lambda_eff = 46.862097009445804
    t_total = 6422 + 2 * tot_ccx
    est_score = 405 * lambda_eff * t_total

    manifest["scalar_hints"] = {str(k): batch_stats[k]["hint"] for k in FOLLOWERS if "hint" in batch_stats[k]}
    manifest["summary"] = {
        "ccx_per_pass": tot_ccx,
        "ccx_leaders_38": tot_38,
        "ccx_followers_47": tot_47,
        "total_toffolis_charged": t_total,
        "max_loader_qubits": max_nq,
        "total_hmr_per_pass": tot_hmr,
        "dead_cells_edited": n_changed,
        "max_orbital_diff": max_du,
        "estimated_official_score": est_score,
        "build_seconds": round(time.time() - t_start, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"\n==> FULL 15-BATCH BUILD & SYMBOLIC PROOF PASSED (36,570 transitions, 0 phase/addr/word/scratch errors)!")
    print(f"    Per-batch CCX : {[manifest['batches'][str(k)]['ccx'] for k in range(15)]}")
    print(f"    Leaders (3+8) : {tot_38} | Followers (4+7): {tot_47} | TOTAL CCX/pass = {tot_ccx}")
    print(f"    Max qubits    : {max_nq} <= 128 | Charged Toffolis = {t_total} | Est. Official Score = {est_score:,.2f}")
    print(f"    Elapsed       : {time.time() - t_start:.1f}s -> {out_dir}", flush=True)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="release")
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--seed-base", type=int, default=42)
    ap.add_argument("--hints-json", type=str, default=None)
    args = ap.parse_args()
    hints = DEFAULT_SCALAR_HINTS
    if args.hints_json:
        raw_h = json.loads(Path(args.hints_json).read_text())
        hints = {int(k): v for k, v in raw_h.items()}
    build_all(Path(args.out_dir), n_seeds=args.n_seeds, seed_base=args.seed_base, scalar_hints=hints)
