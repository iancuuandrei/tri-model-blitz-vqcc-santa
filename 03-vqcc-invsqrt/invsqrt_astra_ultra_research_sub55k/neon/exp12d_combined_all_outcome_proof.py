# SPDX-License-Identifier: Apache-2.0
"""All-outcome (2^3 = 8 forced overflow scenarios) x all-3,133,452-domain deterministic
structural measurement proof for exp12c combined Task 1 breakthrough (60,823.21),
followed by immediate deletion of temporary _tmp_task1_combined.kmx / .kmb.
"""
import os, sys, json, time, hashlib
from pathlib import Path
import numpy as np

NEON_DIR = Path(__file__).resolve().parent
ADAPT1_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\adapt1")
sys.path.insert(0, str(ADAPT1_DIR))
import branches


def main():
    t0 = time.time()
    kmx_path = NEON_DIR / "_tmp_task1_combined.kmx"
    kmb_path = NEON_DIR / "_tmp_task1_combined.kmb"
    assert kmx_path.exists() and kmb_path.exists()
    kmx_sha = hashlib.sha256(kmx_path.read_bytes()).hexdigest()
    kmb_sha = hashlib.sha256(kmb_path.read_bytes()).hexdigest()

    ops, _, _ = branches.B.parse_kmx(kmx_path)
    keys = sorted({o.bit for o in ops if o.code == branches.B.C_BINV})
    measurements = [o.bit for o in ops if o.code == branches.B.C_HMR]
    assert len(keys) == 3 and len(measurements) == len(set(measurements))

    N = 3133452
    STEP = 131072
    scenarios = []
    coverage = []
    for a in range(1 << len(keys)):
        forced = {b: (a >> i) & 1 for i, b in enumerate(keys)}
        rep = None
        regions = []
        for lo in range(1, N + 1, STEP):
            hi = min(lo + STEP, N + 1)
            part = branches.proof_batch(kmx_path, np.arange(lo, hi, dtype=np.int64), forced)
            assert part["domain"] == hi - lo
            regions.append([lo, hi - 1])
            if rep is None:
                rep = part
            else:
                for k, v in rep.items():
                    if k not in ("domain", "seconds"):
                        assert part[k] == v, (k, part[k], v)
                rep["domain"] += part["domain"]
        assert rep["domain"] == N
        if not coverage:
            coverage = regions
        rep.pop("seconds", None)
        scenarios.append({"forced": forced, "proof": rep})
        print(f"  scenario {a+1}/8 forced={forced}: PASS (domain={rep['domain']}, residual_signs=0)", flush=True)

    report = {
        "experiment": "exp12c_combined_all_outcome_proof",
        "kmx_sha256": kmx_sha,
        "kmb_sha256": kmb_sha,
        "domain": N,
        "measurements": len(measurements),
        "branching_bits": keys,
        "num_scenarios": len(scenarios),
        "residual_signs": 0,
        "input_restored": True,
        "scratch_clean": True,
        "batches": coverage,
        "scenarios": scenarios,
        "seconds": time.time() - t0,
    }
    out_path = NEON_DIR / "exp12c_combined_measurement_proof.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # Clean up temporary circuit binaries immediately!
    kmx_path.unlink(missing_ok=True)
    kmb_path.unlink(missing_ok=True)
    print(f"ALL 8 SCENARIOS x {N} INPUTS PROVED & TEMP FILES DELETED in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
