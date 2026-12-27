# SPDX-License-Identifier: Apache-2.0
"""100% Clean-From-Source Apache-2.0 Full-XOR FeMoCo (9,127,45) brot=7 Submission Builder & Certifier!

Builds all 15 angle_k_0..14.kmb loaders strictly from source using our hybrid C++20/Zen-5 AVX-512
compilers:
  - Sliding-Window L=8, H=153 128-qubit Full-XOR compiler (libgf2plan256 + libgf2synth + Grassmann
    Q_perm teardown + Belady farthest-in-future eviction) on high-m_red and low-m_red_l8 slots.
  - General L=16, H=77 126-qubit Full-XOR compiler (libgf2plan + exact zero-mixed GF(2) projection
    + adaptive [5,5,5]/[3,3,3,3,3] partitions) on remaining slots.
  - Takes the strictly lowest-Toffoli exhaustively verified (16x arbitrary-|z>, 0 Z_POW, Q<=128)
    circuit per slot, checkpoints each slot immediately, writes submission.npz, and packages the
    verified submission directory for unmodified 3-salt official verification!
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
VERIFIERS = BASE / "data/official/verifiers"
for p in (str(HERE), str(VERIFIERS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import kickmix as km
from fullxor_compiler import verify_fullxor_exhaustive
from general_fullxor_compiler import plan_and_emit_general_fullxor
from sliding_l8_fullxor_compiler import plan_and_emit_sliding_l8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_kmb(circ: km.Circuit, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Try official kickmix binary serialization (.kmb), verifying round-trip load!
    if hasattr(circ, "to_file"):
        circ.to_file(str(path))
    elif hasattr(circ, "to_bytes"):
        path.write_bytes(circ.to_bytes())
    else:
        km.Circuit.to_file(circ, str(path))


def load_and_verify_kmb(path: Path, delta: np.ndarray, A_real: int, J: int = 5, brot: int = 7) -> dict[str, Any]:
    circ = km.Circuit.from_file(str(path))
    st = circ.operation_statistics()
    chk = verify_fullxor_exhaustive(circ, delta, A_real, J, brot)
    assert chk["ok"], f"Reload verification failed for {path.name}: {chk}"
    assert int(circ.num_qubits) <= 128, f"Qubit cap exceeded on {path.name}: {circ.num_qubits}"
    assert int(st.num_z_pow()) == 0, f"Non-zero Z_POW on {path.name}: {st.num_z_pow()}"
    return {
        "toffoli": int(st.num_toffoli_like),
        "qubits": int(circ.num_qubits),
        "z_pow": int(st.num_z_pow()),
        "bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "exhaustive_fullxor_ok": True,
    }


def main() -> None:
    t0 = time.time()
    out_root = HERE / "verified_submission" / "dfthcsos"
    out_root.mkdir(parents=True, exist_ok=True)
    meta_path = HERE / "verified_submission" / "build_progress.json"

    src_npz = BASE / "sota_strike/chem_astra_8_127_50/guarded.npz"
    zg = np.load(src_npz, allow_pickle=False)
    w = zg["angle_words"].astype(np.int32)
    A_real = len(w)

    # Save clean submission.npz (no pickles!)
    dst_npz = out_root / "submission.npz"
    np.savez(
        dst_npz,
        U=zg["U"],
        W=zg["W"],
        H2_I=zg["H2_I"],
        H1_I=zg["H1_I"],
        Hsym_lower=zg["Hsym_lower"],
        angle_words=zg["angle_words"],
        tree_edges=zg["tree_edges"],
    )

    progress: dict[str, Any] = {}
    if meta_path.exists():
        try:
            progress = json.loads(meta_path.read_text())
        except Exception:
            progress = {}

    # Per-slot strategy: try best clean-from-source compiler(s) and keep strictly lowest verified Toffoli!
    for k in range(15):
        dk = w[:, 5 * k : 5 * (k + 1)].copy()
        if k > 0:
            dk ^= w[:, 5 * (k - 1) : 5 * k]
        kmb_path = out_root / f"angle_k_{k}.kmb"

        # Check existing checkpointed .kmb if already built
        if kmb_path.exists():
            try:
                vinfo = load_and_verify_kmb(kmb_path, dk, A_real)
                if str(k) not in progress:
                    progress[str(k)] = {
                        "loader": k,
                        "mode": "resumed_verified_kmb",
                        "compiler_info": vinfo,
                        "verified_kmb": vinfo,
                    }
                    meta_path.write_text(json.dumps(progress, indent=2))
                print(
                    f"[SKIP/RESUME k={k:2d}] Existing verified .kmb: {vinfo['toffoli']} CCX "
                    f"Q={vinfo['qubits']} Z_POW={vinfo['z_pow']} ({progress[str(k)].get('mode')})",
                    flush=True,
                )
                continue
            except Exception as e:
                print(f"[REBUILD k={k:2d}] Existing .kmb failed check ({e}); rebuilding.", flush=True)

        candidates: list[tuple[str, km.Circuit, dict[str, Any]]] = []

        # 1. Sliding L=8 compiler on k in {0, 1, 2, 3, 5, 7, 11, 14}
        if k in (1, 5, 7, 11):
            c8, i8 = plan_and_emit_sliding_l8(
                dk, A_real, brot=7, J=5, seed=100 + k,
                block_time_s=4.5, n_plan_seeds=5,
                d_boot_target=39, n_perm_deg2=2, qperm_target=84,
                synth_time_s=55.0, num_threads=3, verify=True,
            )
            candidates.append(("sliding_l8_d39", c8, i8))
            print(f"  [k={k:2d} sliding_l8_d39] toffoli={i8['toffoli']} prods={i8['products']} rels={i8['relations']} fb={i8['fallback_drops']} Q={i8['qubits']} ({i8['sec']}s)", flush=True)
        elif k == 0:
            c8, i8 = plan_and_emit_sliding_l8(
                dk, A_real, brot=7, J=5, seed=100,
                block_time_s=4.5, n_plan_seeds=5,
                d_boot_target=39, n_perm_deg2=2, qperm_target=84,
                synth_time_s=55.0, num_threads=3, verify=True,
            )
            candidates.append(("sliding_l8_d39", c8, i8))
            print(f"  [k={k:2d} sliding_l8_d39] toffoli={i8['toffoli']} prods={i8['products']} rels={i8['relations']} fb={i8['fallback_drops']} Q={i8['qubits']} ({i8['sec']}s)", flush=True)
            c16, i16 = plan_and_emit_general_fullxor(
                dk, A_real, brot=7, J=5, seed=200 + k, n_partitions=6, block_time_s=1.5, verify=True,
            )
            candidates.append(("general_l16", c16, i16))
            print(f"  [k={k:2d} general_l16]    toffoli={i16['toffoli']} prods={i16['products']} rels={i16['relations']} Q={i16['qubits']} ({i16['sec']}s)", flush=True)
        elif k in (2, 3, 14):
            c8, i8 = plan_and_emit_sliding_l8(
                dk, A_real, brot=7, J=5, seed=100 + k,
                block_time_s=4.5, n_plan_seeds=6,
                d_boot_target=49, n_perm_deg2=2, qperm_target=84,
                synth_time_s=15.0, num_threads=3, verify=True,
            )
            candidates.append(("sliding_l8_d49", c8, i8))
            print(f"  [k={k:2d} sliding_l8_d49] toffoli={i8['toffoli']} prods={i8['products']} rels={i8['relations']} fb={i8['fallback_drops']} Q={i8['qubits']} ({i8['sec']}s)", flush=True)
            c16, i16 = plan_and_emit_general_fullxor(
                dk, A_real, brot=7, J=5, seed=200 + k, n_partitions=8, block_time_s=2.0, verify=True,
            )
            candidates.append(("general_l16", c16, i16))
            print(f"  [k={k:2d} general_l16]    toffoli={i16['toffoli']} prods={i16['products']} rels={i16['relations']} Q={i16['qubits']} ({i16['sec']}s)", flush=True)
        else:
            # k in {4, 6, 8, 9, 10, 12, 13}: deep L=16 search!
            c16, i16 = plan_and_emit_general_fullxor(
                dk, A_real, brot=7, J=5, seed=200 + k, n_partitions=8, block_time_s=2.0, verify=True,
            )
            candidates.append(("general_l16", c16, i16))
            print(f"  [k={k:2d} general_l16]    toffoli={i16['toffoli']} prods={i16['products']} rels={i16['relations']} Q={i16['qubits']} ({i16['sec']}s)", flush=True)

        # Pick strictly lowest-Toffoli candidate, write .kmb, reload and re-verify!
        win_mode, win_circ, win_info = min(candidates, key=lambda x: (x[2]["toffoli"], x[2]["qubits"]))
        save_kmb(win_circ, kmb_path)
        vinfo = load_and_verify_kmb(kmb_path, dk, A_real)
        assert vinfo["toffoli"] == win_info["toffoli"]
        progress[str(k)] = {
            "loader": k,
            "mode": win_mode,
            "compiler_info": win_info,
            "verified_kmb": vinfo,
        }
        meta_path.write_text(json.dumps(progress, indent=2))
        print(
            f"[SAVED & VERIFIED k={k:2d}] mode={win_mode:14s} toffoli={vinfo['toffoli']:3d} "
            f"Q={vinfo['qubits']:3d} Z_POW={vinfo['z_pow']} bytes={vinfo['bytes']:,}",
            flush=True,
        )

    tot_ccx = sum(progress[str(k)]["verified_kmb"]["toffoli"] for k in range(15))
    max_q = max(progress[str(k)]["verified_kmb"]["qubits"] for k in range(15))
    tot_zpow = sum(progress[str(k)]["verified_kmb"]["z_pow"] for k in range(15))
    proj_T = 6422 + 2 * tot_ccx
    proj_score = 46.862097 * 405 * proj_T
    print("\n" + "=" * 72, flush=True)
    print(f"ALL 15 CLEAN-FROM-SOURCE FULL-XOR LOADERS BUILT & EXHAUSTIVELY VERIFIED!", flush=True)
    print(f"  Per-loader CCX : {[progress[str(k)]['verified_kmb']['toffoli'] for k in range(15)]}", flush=True)
    print(f"  Total CCX/pass : {tot_ccx} | Max Q={max_q} | Total Z_POW={tot_zpow}", flush=True)
    print(f"  Projected Score: {proj_score:,.2f} (T_total={proj_T:,}, Q=405, lam_eff=46.862097)", flush=True)
    print(f"  Total build sec: {time.time() - t0:.1f}s", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
