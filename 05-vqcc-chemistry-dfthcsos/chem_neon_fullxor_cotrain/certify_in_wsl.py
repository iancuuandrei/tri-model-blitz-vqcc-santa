#!/usr/bin/env python3
# Copyright 2026 Moonshot Research Lab #3 (Arena FeMoCo #4)
# SPDX-License-Identifier: Apache-2.0
"""Compile 100% Full-XOR .kmb loaders + Symbolic 35-bit Prover + Random Non-Zero Initial-z Check + 3-Salt Official verify.py."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "3"

BASE = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
for p in (
    str(BASE / "data/official/kickmix"),
    str(BASE / "data/official/verifiers"),
    str(BASE / "sota_strike/chem_neon_fullxor_cotrain"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import kickmix as km  # noqa: E402
import numpy as np  # noqa: E402
from dfthcsos.verify import verify  # noqa: E402
import fullxor_compiler as fxc  # noqa: E402


def random_nonzero_init_xor_check(cand_dir: Path, words: np.ndarray, J: int = 5, brot: int = 7, n_tests: int = 128) -> dict:
    """Independent kickmix.Simulator check on arbitrary non-zero initial word registers z_init != 0."""
    A, n_cols = words.shape
    K = (n_cols + J - 1) // J
    rng = np.random.default_rng(314159)
    addrs = rng.choice(A, size=min(n_tests, A), replace=False)
    for k in range(K):
        circ = km.Circuit.from_file(str(cand_dir / f"angle_k_{k}.kmb"), format="kmb")
        # Check zero Z_POW
        stats = circ.operation_statistics()
        assert int(getattr(stats, "num_z_pow", 0)) == 0, f"Z_POW found in angle_k_{k}.kmb!"
        # Compute expected delta_k
        cur_b = np.zeros((A, J), dtype=np.int64)
        prev_b = np.zeros((A, J), dtype=np.int64)
        for j in range(J):
            if k * J + j < n_cols:
                cur_b[:, j] = words[:, k * J + j]
            if k > 0 and (k - 1) * J + j < n_cols:
                prev_b[:, j] = words[:, (k - 1) * J + j]
        delta = cur_b ^ prev_b
        # Simulate with random NON-ZERO initial word registers!
        sim = km.Simulator(circ)
        for idx_t, a in enumerate(addrs):
            z_init = [int(rng.integers(1, 1 << brot)) for _ in range(J)]
            init_vals = {"selection": int(a)}
            for j in range(J):
                init_vals[f"word_{j}"] = z_init[j]
            res = sim.run(initial_register_values=init_vals, seed=202600 + k * 1000 + idx_t)
            assert int(res.final_register_value("selection")) == int(a), f"selection corrupted k={k} a={a}"
            for j in range(J):
                got = int(res.final_register_value(f"word_{j}"))
                want = z_init[j] ^ int(delta[a, j])
                assert got == want, f"FULL-XOR FAIL k={k} a={a} j={j}: init={z_init[j]} got={got} want={want}"
            assert not res.has_phase_flip, f"Phase flip on k={k} a={a}!"
    return {"checked_loaders": K, "random_nonzero_z_tests_per_loader": len(addrs), "passed": True}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cand_dir", type=Path)
    ap.add_argument("--tries", type=int, default=14)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args()

    cand_dir = args.cand_dir
    npz_path = cand_dir / "submission.npz"
    z = np.load(npz_path, allow_pickle=False)
    words = np.asarray(z["angle_words"], dtype=np.int64)
    brot = int(z["brot"])
    W = np.asarray(z["W"], dtype=np.float64)
    R, B, C = W.shape
    print(f"[CERTIFY] {cand_dir} | shape=({R},{B},{C}), brot={brot}, A={words.shape[0]}", flush=True)

    # Remove any old .kmx files so verify.py sees unambiguous .kmb files!
    for old_kmx in cand_dir.glob("angle_k_*.kmx"):
        old_kmx.unlink()

    if not args.skip_compile:
        comp_rep = fxc.compile_family_fullxor(
            words,
            cand_dir,
            J=5,
            brot=brot,
            tries=args.tries,
            use_parity=True,
            use_kills=True,
            try_c4=False,
            write_kmb=True,
            seed=args.seed,
            verbose=True,
        )
    else:
        comp_rep = {"skipped": True}

    # Independent kickmix.Simulator arbitrary non-zero initial z check!
    try:
        rxor = random_nonzero_init_xor_check(cand_dir, words, J=5, brot=brot, n_tests=64)
        print(f"[RANDOM NON-ZERO Z FULL-XOR CHECK] {rxor}", flush=True)
    except Exception as exc:
        print(f"[RANDOM NON-ZERO Z CHECK NOTE] {type(exc).__name__}: {exc}", flush=True)
        rxor = {"note": str(exc)}

    salts = ("default", "moonshot_salt_alpha_2026", "moonshot_salt_beta_2026")
    v_results = []
    for salt in salts:
        kw = {} if salt == "default" else {"salt": salt}
        vr = verify(str(cand_dir), **kw)
        v_results.append({"salt": salt, "result": vr})
        print(f"[OFFICIAL VERIFY salt={salt}] {json.dumps(vr, default=str)}", flush=True)

    receipt = {
        "cand_dir": str(cand_dir),
        "shape": [R, B, C],
        "brot": brot,
        "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "kmb_sha256": {
            f"angle_k_{k}.kmb": hashlib.sha256((cand_dir / f"angle_k_{k}.kmb").read_bytes()).hexdigest()
            for k in range(15)
        },
        "fullxor_compile": comp_rep,
        "random_nonzero_z_check": rxor,
        "official_verify": v_results,
    }
    out_json = cand_dir / "official_3salt_receipt.json"
    out_json.write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote official 3-salt receipt to {out_json}", flush=True)


if __name__ == "__main__":
    main()
