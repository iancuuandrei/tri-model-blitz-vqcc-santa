# SPDX-License-Identifier: Apache-2.0
"""Verify 100% byte-identical clean rebuild of a release directory from guarded.npz using ONLY scalar hints."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from build_submission import build_all


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", type=str, default="release")
    ap.add_argument("--rebuild-dir", type=str, default="release_rebuild")
    ap.add_argument("--out-json", type=str, default="verify_logs/clean_rebuild.json")
    ap.add_argument("--keep-rebuild", action="store_true")
    args = ap.parse_args()

    ref_dir = Path(args.ref_dir)
    reb_dir = Path(args.rebuild_dir)
    if reb_dir.exists():
        shutil.rmtree(reb_dir)

    ref_manifest = json.loads((ref_dir / "manifest.json").read_text())
    raw_hints = ref_manifest.get("scalar_hints", {})
    # Extract ONLY pure scalar tuples (peel, plan, mode, seed) — zero matrices or gate lists!
    scalar_hints = {
        int(k): {
            "peel": list(v["peel"]),
            "plan": list(v["plan"]),
            "mode": str(v["mode"]),
            "seed": int(v["seed"]),
        }
        for k, v in raw_hints.items()
    }
    print(f"[REBUILD] Rebuilding {ref_dir} -> {reb_dir} using ONLY scalar hints for {len(scalar_hints)} followers...", flush=True)
    t0 = time.time()
    reb_manifest = build_all(reb_dir, n_seeds=2, seed_base=42, scalar_hints=scalar_hints)
    dt = round(time.time() - t0, 2)

    files_to_check = ["submission.npz"] + [f"angle_k_{k}.kmb" for k in range(15)]
    results = {}
    all_match = True
    for fname in files_to_check:
        h_ref = sha256_file(ref_dir / fname)
        h_reb = sha256_file(reb_dir / fname)
        ok = (h_ref == h_reb)
        all_match = all_match and ok
        results[fname] = {"ref_sha256": h_ref, "rebuild_sha256": h_reb, "match": ok}
        print(f"  [{'MATCH' if ok else 'DIFF '}] {fname:16s} {h_ref}", flush=True)

    report = {
        "ref_dir": str(ref_dir),
        "all_16_byte_identical": all_match,
        "matched_count": sum(1 for v in results.values() if v["match"]),
        "total_files": len(files_to_check),
        "rebuild_seconds": dt,
        "scalar_hints_used": scalar_hints,
        "files": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    if not args.keep_rebuild and reb_dir.exists():
        shutil.rmtree(reb_dir)
    assert all_match, "Clean rebuild SHA-256 mismatch!"
    print(f"\n==> BYTE-IDENTICAL CLEAN REBUILD PASSED: {report['matched_count']}/{report['total_files']} files matched in {dt}s!", flush=True)


if __name__ == "__main__":
    main()
