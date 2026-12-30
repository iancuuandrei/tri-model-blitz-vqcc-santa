# SPDX-License-Identifier: Apache-2.0
"""Honest 64-shot native Windows Kickmix + raw FCIDUMP official verifier for #129 H2_I-snapped tables.

Parses the official FeMoCo76o113e FCIDUMP ONCE (read-only, SHA-256 pinned) under hard RSS <= 255 MB,
then runs unmodified official dfthcsos.verify.evaluate_circuits(..., shots_per_address=64, salt='129-native')
and dfthcsos.verify.rejection_reason on the specified families.
"""
from __future__ import annotations

import gc
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("RSS126", "250000000")

from guard126 import (
    DIR_100,
    DIR_112,
    DIR_122,
    ROOT,
    peak_rss_bytes,
    ref,
    save_json,
    sha256_file,
)
from dfthcsos import verify as official_verify
import numpy as np


def verify_family(tag: str, kmb_dir: Path, npz_path: Path, raw_ref: dict, salt: str = "129-native") -> dict:
    t0 = time.perf_counter()
    work = kmb_dir
    work.mkdir(parents=True, exist_ok=True)
    for k in range(15):
        src_k = kmb_dir / f"angle_k_{k}.kmb"
        dst_k = work / f"angle_k_{k}.kmb"
        assert src_k.is_file(), f"missing {src_k}"
        if not dst_k.is_file() or sha256_file(src_k) != sha256_file(dst_k):
            shutil.copyfile(src_k, dst_k)
    sub_dst = work / "submission.npz"
    assert sha256_file(npz_path)==sha256_file(sub_dst)
    with np.load(sub_dst, allow_pickle=False) as z:
        edges = np.array(z["tree_edges"], dtype=np.int64)
    np.save(work / "tree_edges.npy", edges)

    params = ref.load_factorization(sub_dst)
    params.update(ref.load_fixed_shifts())
    w, W, S, beta_1 = official_verify.native_inputs(params)
    inputs = official_verify.SubmissionInputs(
        factorization_file=sub_dst,
        params=params,
        ref=raw_ref,
        w=w,
        W=W,
        S=S,
        beta_1=beta_1,
        energy_upper=ref.UPPER_ENERGY,
    )
    res = official_verify.evaluate_circuits(inputs, work, edges, shots_per_address=64, salt=salt)
    reason = official_verify.rejection_reason(res["metrics"], res["resources"])
    assert reason is None, f"REJECTED {tag}: {reason}"

    dt = round(time.perf_counter() - t0, 2)
    summary = dict(
        status="PASS",
        tag=tag,
        score=float(res["score"]),
        lambda_eff=float(res["metrics"]["lambda_eff"]),
        toffoli_count=float(res["resources"]["toffoli"]),
        num_qubits=int(res["resources"]["qubits"]),
        brot=int(res["brot"]),
        batch_size=int(res["batch_size"]),
        verified_shots=int(res["verified_shots"]),
        submission_sha256=res["submission_sha256"],
        npz_source=str(npz_path),
        npz_sha256=sha256_file(sub_dst),
        kmb_source_dir=str(kmb_dir),
        metrics={k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in res["metrics"].items()},
        resources=res["resources"],
        elapsed_s=dt,
        peak_rss_bytes=peak_rss_bytes(),
    )
    print(
        f"[OFFICIAL 64-SHOT PASS] {tag:32s} | score={summary['score']:14.2f} | "
        f"e1={summary['metrics']['error_1']*1000:7.4f} e2={summary['metrics']['error_2']*1000:7.4f} mHa | "
        f"lam={summary['lambda_eff']:.6f} | CCX/pass={summary['resources']['angles_toffoli_per_pass']:.0f} | "
        f"Q={summary['num_qubits']} | rss={summary['peak_rss_bytes']/1e6:.1f}MB ({dt}s)",
        flush=True,
    )
    gc.collect()
    return summary


def main() -> None:
    t0 = time.perf_counter()
    fcidump = ref.check_fcidump()
    assert sha256_file(fcidump) == "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd"
    raw_ref = ref.load_reference(fcidump)
    for arr in raw_ref.values():
        if isinstance(arr, np.ndarray):
            arr.flags.writeable = False
    print(f"Parsed official FCIDUMP once in {time.perf_counter()-t0:.1f}s | rss={peak_rss_bytes()/1e6:.1f}MB", flush=True)

    import sys
    for tag in sys.argv[1:]:
        z=verify_family(tag,ROOT/'compiled'/tag,ROOT/'exports'/(tag+'.npz'),raw_ref)
        save_json(ROOT/'receipts'/('native_'+tag+'.json'),z)
if __name__=='__main__':main()


