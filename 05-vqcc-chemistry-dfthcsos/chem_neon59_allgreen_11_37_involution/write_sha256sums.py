# SPDX-License-Identifier: Apache-2.0
"""Generate final SHA256SUMS.txt covering all release artifacts and verification receipts."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    targets = [
        "release/best.zip",
        "source.zip",
        "RESULTS.md",
        "release/submission.npz",
        *[f"release/angle_k_{k}.kmb" for k in range(15)],
        "release/manifest.json",
        "bench_summary.json",
        "verify_logs/verify_default.json",
        "verify_logs/verify_allgreen59-A.json",
        "verify_logs/verify_allgreen59-B.json",
        "verify_logs/clean_rebuild.json",
        "verify_logs/independent_zip_audit.json",
    ]
    lines = []
    for rel in targets:
        p = ROOT / rel
        assert p.exists(), f"Missing artifact for SHA256SUMS: {p}"
        lines.append(f"{sha256_file(p)}  {rel}")
    out = ROOT / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SHA256SUMS.txt] Wrote {len(lines)} entries -> {out}")


if __name__ == "__main__":
    main()
