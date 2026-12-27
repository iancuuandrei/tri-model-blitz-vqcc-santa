# SPDX-License-Identifier: Apache-2.0
"""Clean-room deterministic full-family compiler, symbolic/mutation prover,
isolated clean-rebuild verifier, and packager for FeMoCo76o113e (11,127,37), brot=7.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
import numpy as np

from compiler_m8 import compile_m8_batch
from kmb59 import verify_kmb_full

ROOT = Path(__file__).resolve().parent


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_deterministic_zip(out_zip: Path, file_pairs):
    """Write deterministic ZIP with fixed timestamp & sorted member order."""
    with zipfile.ZipFile(out_zip, "w") as zf:
        for src_path, arc_name in sorted(file_pairs, key=lambda x: x[1]):
            zi = zipfile.ZipInfo(arc_name, (2026, 1, 1, 0, 0, 0))
            zi.create_system = 3
            zi.external_attr = 0o100644 << 16
            zf.writestr(zi, Path(src_path).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def _worker_compile_one(args):
    npz_path, k, J, reclaim_low, d_target_list, seed, pair_restarts, n_threads_inner, n_anc, n_lock, lock_slack, out_dir = args
    aw = np.load(npz_path, allow_pickle=False)["angle_words"]
    raw_kmb, stats = compile_m8_batch(
        aw, k, J,
        d_target_list=d_target_list,
        reclaim_low=reclaim_low,
        seed=seed,
        n_threads=n_threads_inner,
        pair_restarts=pair_restarts,
        verify=True,
        n_anc_opt=n_anc,
        n_lock_opt=n_lock,
        lock_slack=lock_slack,
    )
    out_path = Path(out_dir) / f"angle_k_{k}.kmb"
    out_path.write_bytes(raw_kmb)
    return k, stats


def verify_npz_integrity(npz_path: Path):
    """Verify submission.npz arrays, Givens decoding, and bit-6 == bit-5 invariant."""
    d = np.load(npz_path, allow_pickle=False)
    aw = d["angle_words"].astype(np.int64)
    E = d["tree_edges"].astype(np.int64)
    U = d["U"]
    W = d["W"]
    R, B, C = W.shape
    A = len(aw)
    assert (R, B, C) == (11, 127, 37) and A == 76 + R * B == 1473 and aw.shape == (1473, 75)
    assert aw.min() >= 0 and aw.max() <= 127
    assert np.array_equal((aw >> 5) & 1, (aw >> 6) & 1), "bit-6 == bit-5 gauge broken!"
    # Decode Givens tree and check match against U[rho, b, :]
    V = np.zeros((A, 76), dtype=np.float64)
    V[:, 0] = 1.0
    for j, (p, c) in enumerate(E):
        ang = aw[:, j] * (np.pi / 64.0)
        V[:, c] = V[:, p] * np.sin(ang)
        V[:, p] *= np.cos(ang)
    max_du = float(np.max(np.abs(V[76:] - U.reshape(-1, 76))))
    assert max_du < 1e-13, f"Decoded U mismatch: {max_du}"
    return {"R": R, "B": B, "C": C, "A": A, "max_du": max_du, "sha256": sha256_file(npz_path)}


def build_all(
    npz_path: Path,
    out_dir: Path,
    J: int = 5,
    reclaim_low: int = 0,
    d_target_list=None,
    seed: int = 42,
    pair_restarts: int = 8,
    max_workers: int = 5,
    n_threads_inner: int = 4,
    n_anc: int = 9,
    n_lock: int = 13,
    lock_slack: int = 24,
):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy submission.npz verbatim (byte-for-byte identical to V3-APEX official-passing input!)
    sub_dst = out_dir / "submission.npz"
    shutil.copy2(npz_path, sub_dst)
    npz_info = verify_npz_integrity(sub_dst)
    print(f"[NPZ OK] {sub_dst.name} sha256={npz_info['sha256']} max_du={npz_info['max_du']:.3e}", flush=True)

    K = math.ceil(75 / J)
    if d_target_list is None:
        d_target_list = [18, 17, 16, 15, 14] if J == 5 else [22, 21, 20, 19, 18]

    tasks = [
        (str(sub_dst), k, J, reclaim_low, list(d_target_list), seed, pair_restarts, n_threads_inner, n_anc, n_lock, lock_slack, str(out_dir))
        for k in range(K)
    ]
    results = [None] * K
    if max_workers == 1:
        for arg in tasks:
            k, st = _worker_compile_one(arg)
            results[k] = st
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_worker_compile_one, arg) for arg in tasks]
            for fut in as_completed(futs):
                k, st = fut.result()
                results[k] = st

    # Independent sequential full-family proof pass over serialized files on disk!
    aw = np.load(sub_dst, allow_pickle=False)["angle_words"].astype(np.int64)
    aw_pad = np.pad(aw, ((0, 0), (0, K * J - 75)))
    proof_entries = []
    for k in range(K):
        raw = (out_dir / f"angle_k_{k}.kmb").read_bytes()
        prev_J = np.zeros((1473, J), dtype=np.int64) if k == 0 else aw_pad[:, (k - 1) * J : k * J]
        next_J = aw_pad[:, k * J : (k + 1) * J]
        vi = verify_kmb_full(raw, prev_J, next_J, ns=11, brot=7, run_mutations=True)
        assert vi["sha256"] == results[k]["sha256"]
        assert vi["ccx"] == results[k]["ccx"]
        assert vi["word_controls"] == 0 and vi["z_pow"] == 0
        assert vi["nq"] <= 128 and vi["max_id"] < 699050
        assert vi["mutations_rejected"] == 20
        proof_entries.append({**results[k], **vi})

    total_ccx = sum(e["ccx"] for e in proof_entries)
    total_mut = sum(e["mutations_rejected"] for e in proof_entries)
    max_nq = max(e["nq"] for e in proof_entries)
    max_id = max(e["max_id"] for e in proof_entries)
    manifest = {
        "contract": "strict_xor_and_reachable_involution",
        "J": J,
        "M": 8,
        "K": K,
        "brot": 7,
        "A": 1473,
        "reclaim_low": reclaim_low,
        "seed": seed,
        "pair_restarts": pair_restarts,
        "n_threads_inner": n_threads_inner,
        "n_anc": n_anc,
        "n_lock": n_lock,
        "lock_slack": lock_slack,
        "d_target_list": list(d_target_list),
        "ccx_per_pass": total_ccx,
        "max_qubits": max_nq,
        "max_id": max_id,
        "word_controls": 0,
        "z_pow": 0,
        "total_mutations_rejected": total_mut,
        "elapsed_seconds": round(time.time() - t0, 2),
        "submission_npz": npz_info,
        "loaders": proof_entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Package release/best.zip (ONLY submission.npz + angle_k_0..K-1.kmb!)
    zip_members = [(sub_dst, "submission.npz")] + [(out_dir / f"angle_k_{k}.kmb", f"angle_k_{k}.kmb") for k in range(K)]
    best_zip = out_dir / "best.zip"
    make_deterministic_zip(best_zip, zip_members)
    manifest["best_zip_sha256"] = sha256_file(best_zip)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"\n[BUILD COMPLETE] J={J}, K={K}, CCX/pass={total_ccx}, max_nq={max_nq}, max_id={max_id}, "
        f"wc=0, z_pow=0, mutations={total_mut}/{20*K}, best.zip sha256={manifest['best_zip_sha256']} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    npz = Path(sys.argv[1])
    out = Path(sys.argv[2])
    J = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    rec = int(sys.argv[4]) if len(sys.argv) > 4 else (0 if J == 5 else 4)
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 42
    restarts = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    workers = int(sys.argv[7]) if len(sys.argv) > 7 else 5
    build_all(npz, out, J=J, reclaim_low=rec, seed=seed, pair_restarts=restarts, max_workers=workers)
