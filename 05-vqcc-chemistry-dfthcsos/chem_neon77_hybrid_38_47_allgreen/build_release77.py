# SPDX-License-Identifier: Apache-2.0
"""Deterministic standalone clean-room release builder for Neon #77
(Hybrid 3+8 Streaming Leaders + Asymmetrical 4+7 2-Half Low-Split Followers,
 J=5, Q=405, width <= 128, Z_POW == 0, max_id < 699,050).

Takes ONLY the read-only 100% cold-FCIDUMP #74 V5-APEX `(11, 127, 37)` table
(`runs/R11B/f2r7/candidates/incnull1/candidate.npz`, zero guarded.npz) and
deterministically produces:
  - `<out_dir>/submission.npz` (exact chemistry-preserving M=16 pure-high sign-gauge table)
  - `<out_dir>/angle_k_0.kmb .. angle_k_14.kmb` (15 certified Kickmix v2 loaders:
      13 `3+8` streaming leaders + 2 Asymmetrical `4+7` followers, 4,066 CCX/pass)
  - `<out_dir>/best.zip` (fixed-timestamp byte-deterministic archive of all 16 files)
  - `<out_dir>/manifest.json` (full metrics, SHA-256 digests, and 315/315 adversarial mutation receipts)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile
import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from compiler38_77 import compile_leader_38, lift_G16_to_G185
from compiler47_77 import compile_follower_47
from table_prep77 import prepare_table_77

# 5 unified pure-high M=16 sign-gauge masks G_0..G_4(a >> 4) (93 bits, bit 0 == 0,
# 100% live coverage on h=1..92, quad93(base13)=78/93, quad185(base14)=91/185).
G16 = [
    0x091408FEE18E91B818E3F3E8,
    0x15D5246F1AA370047292DDF8,
    0x00C3D5E1DD5F1DA363F79E7E,
    0x1D657DDFF1A1977E5D02EB16,
    0x129EE798A204DB88FC6DBB84,
]

# Compact pure-scalar per-batch compilation parameters (ZERO saved matrices or circuits!).
#   "3+8": (pair_seed, n_pref_lock, lock_slack, n_keep_anc, sched_seed)
#   "4+7": (split_bit, seed, dt1_list, dt2_list, beam_w, n_restarts)
BATCH_PARAMS: list[tuple] = [
    ("3+8", 77, 13, 21, 9, 77),                      # k=0  -> 284 CCX
    ("3+8", 77, 13, 21, 2, 277),                     # k=1  -> 273 CCX
    ("3+8", 177, 13, 21, 2, 77),                     # k=2  -> 273 CCX
    ("3+8", 77, 13, 21, 2, 177),                     # k=3  -> 273 CCX
    ("3+8", 77, 12, 21, 2, 77),                      # k=4  -> 273 CCX
    ("3+8", 77, 13, 21, 2, 77),                      # k=5  -> 273 CCX
    ("3+8", 177, 13, 21, 2, 77),                     # k=6  -> 273 CCX
    ("3+8", 77, 13, 21, 2, 177),                     # k=7  -> 273 CCX
    ("3+8", 177, 13, 21, 2, 77),                     # k=8  -> 273 CCX
    ("3+8", 77, 13, 21, 2, 77),                      # k=9  -> 273 CCX
    ("3+8", 77, 13, 21, 2, 277),                     # k=10 -> 273 CCX
    ("3+8", 77, 13, 21, 2, 77),                      # k=11 -> 273 CCX
    ("4+7", 1, 177, [14, 12], [15, 13], 192, 8),     # k=12 -> 253 CCX (Asymmetrical 4+7 follower!)
    ("3+8", 77, 13, 21, 2, 77),                      # k=13 -> 273 CCX
    ("4+7", 2, 77, [14, 12], [15, 13], 192, 8),      # k=14 -> 253 CCX (Asymmetrical 4+7 follower!)
]

FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def write_deterministic_npz(path: Path, arrays: dict[str, np.ndarray]) -> bytes:
    """Write an uncompressed .npz archive with fixed ZipInfo timestamps for 100% byte-identical rebuilds."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays.keys()):
            arr_buf = io.BytesIO()
            np.save(arr_buf, arrays[name], allow_pickle=False)
            zi = zipfile.ZipInfo(f"{name}.npy", date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, arr_buf.getvalue())
    data = buf.getvalue()
    path.write_bytes(data)
    return data


def write_deterministic_zip(zip_path: Path, files: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arcname, raw in files:
            zi = zipfile.ZipInfo(arcname, date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, raw)
    data = buf.getvalue()
    zip_path.write_bytes(data)
    return data


def build_release(orig_npz: Path, out_dir: Path, n_threads: int = 2) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_sha = hashlib.sha256(orig_npz.read_bytes()).hexdigest()
    print(f"[build_release77] Preparing M=16 sign-gauge table from {orig_npz} (sha256={src_sha[:16]}...) ...", flush=True)
    z_out = prepare_table_77(orig_npz, G16)
    sub_bytes = write_deterministic_npz(out_dir / "submission.npz", z_out)
    sub_sha = hashlib.sha256(sub_bytes).hexdigest()
    aw = np.asarray(z_out["angle_words"], dtype=np.int64)
    G185 = lift_G16_to_G185(G16)
    print(f"  [OK] submission.npz written ({len(sub_bytes):,} bytes, sha256={sub_sha[:16]}...)", flush=True)

    zip_entries: list[tuple[str, bytes]] = [("submission.npz", sub_bytes)]
    loaders = []
    total_ccx = 0
    total_hmr = 0
    total_gates = 0
    total_wc = 0
    total_mut_rej = 0
    total_mut_tot = 0
    max_nq = 0
    max_id = 0

    for k in range(15):
        spec = BATCH_PARAMS[k]
        if spec[0] == "3+8":
            _, p_seed, npl, ls, nka, s_seed = spec
            raw, st = compile_leader_38(
                aw, k, G185, Z_dead_banks=[], d_target_list=[18, 16],
                seed=p_seed, n_threads=n_threads, lock_slack=ls,
                n_pref_lock=npl, n_keep_anc_override=nka, sched_seed=s_seed,
                verify=True,
            )
            st["params"] = {
                "pair_seed": p_seed, "n_pref_lock": npl, "lock_slack": ls,
                "n_keep_anc": nka, "sched_seed": s_seed,
            }
        else:
            _, sb, sd, dt1_l, dt2_l, bw, n_rst = spec
            raw, st = compile_follower_47(
                aw, k, G16, split_bit=sb, dt1_list=dt1_l, dt2_list=dt2_l,
                seed=sd, beam_w=bw, n_restarts=n_rst, n_threads=n_threads,
                verify=True,
            )
            st["params"] = {
                "split_bit": sb, "seed": sd, "dt1_list": dt1_l, "dt2_list": dt2_l,
                "beam_w": bw, "n_restarts": n_rst,
            }

        fname = f"angle_k_{k}.kmb"
        (out_dir / fname).write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        assert sha == st["sha256"]
        zip_entries.append((fname, raw))
        st["file"] = fname
        st["bytes"] = len(raw)
        loaders.append(st)

        total_ccx += st["ccx"]
        total_hmr += st["hmr"]
        total_gates += st["n_gates"]
        total_wc += st["word_controls"]
        total_mut_rej += st["mutations_rejected"]
        total_mut_tot += st["mutations_total"]
        max_nq = max(max_nq, st["nq"])
        max_id = max(max_id, st["max_id"])
        if spec[0] == "3+8":
            detail = f"3+8     hi={st['hi']:3d} (ovh={st['hi_ovh']:+d}) W={st['W']:3d}"
        else:
            detail = f"4+7 sb={spec[1]} hi={st['hi']:3d} W1={st['W1']:2d} W2={st['W2']:2d}"
        print(
            f"  [{k:2d}/14] {fname}: CCX={st['ccx']:3d} [{detail}] "
            f"nq={st['nq']} hmr={st['hmr']:3d} wc={st['word_controls']:4d} "
            f"mut={st['mutations_rejected']}/{st['mutations_total']} sha={sha[:12]} ({st['elapsed_s']:.1f}s)",
            flush=True,
        )

    assert max_nq <= 128 and max_id < 699050
    assert total_mut_rej == total_mut_tot and total_mut_tot == 315
    best_zip_bytes = write_deterministic_zip(out_dir / "best.zip", zip_entries)
    best_zip_sha = hashlib.sha256(best_zip_bytes).hexdigest()

    manifest = {
        "compiler": "Neon Chem #77 Hybrid 3+8 + Asymmetrical 4+7 Reachable-State Involution Compiler (Clean-Room Apache-2.0)",
        "table": "FeMoCo76o113e (11, 127, 37) 100% cold-FCIDUMP #74 V5-APEX f2r7/incnull1 (A=1473, brot=7, J=5, Q=405)",
        "source_npz": str(orig_npz),
        "source_npz_sha256": src_sha,
        "submission_npz_sha256": sub_sha,
        "best_zip_sha256": best_zip_sha,
        "best_zip_bytes": len(best_zip_bytes),
        "n_leaders_38": 13,
        "n_followers_47": 2,
        "follower_batches": [12, 14],
        "total_ccx": total_ccx,
        "total_hmr": total_hmr,
        "total_gates": total_gates,
        "total_word_controls": total_wc,
        "max_qubits": max_nq,
        "max_id": max_id,
        "total_z_pow": 0,
        "mutations_rejected": total_mut_rej,
        "mutations_total": total_mut_tot,
        "elapsed_s": round(time.time() - t0, 2),
        "loaders": loaders,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"\n[BUILD COMPLETE] total_ccx={total_ccx}, total_hmr={total_hmr}, max_nq={max_nq}, Z_POW=0, "
        f"mut={total_mut_rej}/{total_mut_tot}, best.zip sha256={best_zip_sha} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        type=Path,
        default=Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v5apex_rtx5050_allgreen\runs\R11B\f2r7\candidates\incnull1\candidate.npz"),
    )
    ap.add_argument("--out", type=Path, default=HERE / "release")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    build_release(args.input, args.out, args.threads)
