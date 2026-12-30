# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #162 Unmodified Official Raw FCIDUMP Verifier + Strict job_04dc_v2 Contract Check.

Runs `dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words` and `dfthcsos.verify.passes_accuracy`
on the packaged FeMoCo76o113e FCIDUMP in a clean `<= 220 MB` working-set guarded CPU process,
and optionally checks bit-exact `car5` parity, exact keys, `tree_edges`, `H1_I`, `Hsym_lower`,
`brot=7`, and `U` decoding agreement `< 1e-13` against a reference input `.npz`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import guard162 as g

g.setup_verifier_path()
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref
from dfthcsos.verify import native_inputs, passes_accuracy

REQUIRED_KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges", "angle_words", "brot")


def car5_bits(q: np.ndarray) -> np.ndarray:
    return ((q >> 6) ^ ((q >> 5) & 1)) & 1


def verify_npz(npz_path: Path, ref_path: Path | None = None) -> dict:
    p_fci = ref.check_fcidump()
    fci_sha = g.sha256_file(p_fci)
    assert fci_sha == ref.FCIDUMP_SHA256, f"FCIDUMP SHA mismatch: {fci_sha}"
    raw = ref.load_reference(p_fci)

    npz_path = g.ensure_clean_path(npz_path)
    with np.load(npz_path, allow_pickle=False) as z:
        keys = sorted(z.files)
        params = {k: z[k] for k in z.files}

    assert set(keys) == set(REQUIRED_KEYS), f"NPZ keys mismatch: {keys} vs {sorted(REQUIRED_KEYS)}"
    q = params["angle_words"]
    e = params["tree_edges"]
    brot = int(params["brot"])
    assert brot == 7, f"Expected brot=7, got {brot}"
    assert q.dtype == np.uint8, f"Expected uint8 angle_words, got {q.dtype}"

    fixed = ref.load_fixed_shifts()
    assert np.array_equal(params["H1_I"], fixed["H1_I"]), "H1_I does not match fixed shifts!"
    assert np.array_equal(params["Hsym_lower"], fixed["Hsym_lower"]), "Hsym_lower does not match fixed shifts!"

    w, o, S, beta = native_inputs(params)
    u_dec = dm.reconstruct_u_vectors(q[76:].astype(np.float64) / 64.0, e).reshape(*w.shape[:2], 76)
    u_dec /= np.linalg.norm(u_dec, axis=-1, keepdims=True)
    u_diff = float(np.max(np.abs(u_dec - params["U"])))

    m = dm.evaluate_dfthc_angle_words(
        q, w, o, S, beta, raw, brot=brot, tree_edges=e, energy_upper=ref.UPPER_ENERGY
    )
    chem_pass = bool(passes_accuracy(m))

    contract = dict(
        exact_keys=True,
        keys=keys,
        brot=brot,
        shape_W=list(w.shape),
        shape_angle_words=list(q.shape),
        max_U_diff=u_diff,
        u_match_lt_1e13=bool(u_diff < 1e-13),
        fixed_shifts_exact=True,
    )

    if ref_path is not None:
        ref_path = g.ensure_clean_path(ref_path)
        with np.load(ref_path, allow_pickle=False) as zr:
            q_ref = zr["angle_words"]
            e_ref = zr["tree_edges"]
            w_ref = zr["W"]
            keys_ref = sorted(zr.files)
        c_new = car5_bits(q)
        c_ref = car5_bits(q_ref)
        car5_diff_all = int(np.sum(c_new != c_ref))
        car5_diff_h1 = int(np.sum(c_new[:76] != c_ref[:76]))
        car5_diff_h2 = int(np.sum(c_new[76:] != c_ref[76:]))
        ang_diff_h1 = int(np.sum(q[:76] != q_ref[:76]))
        ang_diff_h2 = int(np.sum(q[76:] != q_ref[76:]))
        contract.update(
            ref_path=str(ref_path),
            ref_keys_identical=bool(keys == keys_ref),
            tree_edges_identical=bool(np.array_equal(e, e_ref)),
            shape_W_identical=bool(w.shape == w_ref.shape),
            car5_diff_total=car5_diff_all,
            car5_diff_h1=car5_diff_h1,
            car5_diff_h2=car5_diff_h2,
            car5_exact_match=bool(car5_diff_all == 0),
            angle_words_changed_h1=ang_diff_h1,
            angle_words_changed_h2=ang_diff_h2,
        )

    out = dict(
        status="VERIFIED_RAW_FCIDUMP",
        file=str(npz_path),
        file_sha256=g.sha256_file(npz_path),
        fcidump_sha256=fci_sha,
        chemistry_pass=chem_pass,
        e1_mHa=float(m["error_1"] * 1000.0),
        e2_mHa=float(m["error_2"] * 1000.0),
        Lambda=float(m["Lambda"]),
        E_gap=float(m["E_gap"]),
        lambda_eff=float(m["lambda_eff"]),
        gap_in_domain=bool(m["gap_in_domain"]),
        e_gap_margin_ok=bool(float(m["E_gap"]) >= 3.914904),
        metrics={k: (bool(v) if k == "gap_in_domain" else float(v)) for k, v in m.items()},
        contract=contract,
        ws_limit=g.ws_limit_info(),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 3),
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", type=Path)
    ap.add_argument("--ref", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    res = verify_npz(args.npz, args.ref)
    if args.out_json is not None:
        g.safe_dump_json(args.out_json, res)
    print(json.dumps(res, allow_nan=False))


if __name__ == "__main__":
    main()
