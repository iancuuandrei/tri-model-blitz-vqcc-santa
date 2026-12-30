# SPDX-License-Identifier: Apache-2.0
"""Clean-room deterministic fusion of #168 (fixed-word lambda_eff=46.922709) + #169 (3,585 CCX/pass at 0.000 mHa)."""
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np

OUT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_170_certify_168_169_254m93_allgreen")
ZIP168 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_168_astra_masked_minrank_h1refit_passing_bases\best.zip")
ZIP169 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_169_astra_nonseparable_47_xag_compiler_breaker\best.zip")

REL = OUT / "release"
LOGS = OUT / "verify_logs"
REL.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(ZIP169, "r") as z169:
    for info in z169.infolist():
        if info.filename == "submission.npz":
            continue
        dst = REL / info.filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(z169.read(info.filename))
    raw169 = z169.read("submission.npz")

with zipfile.ZipFile(ZIP168, "r") as z168:
    raw168 = z168.read("submission.npz")

tmp168 = OUT / "_tmp168.npz"
tmp169 = OUT / "_tmp169.npz"
tmp168.write_bytes(raw168)
tmp169.write_bytes(raw169)

with np.load(tmp168, allow_pickle=False) as d168, np.load(tmp169, allow_pickle=False) as d169:
    assert np.array_equal(d168["tree_edges"], d169["tree_edges"]), "tree_edges mismatch"
    u_diff = float(np.max(np.abs(d168["U"].astype(float) - d169["U"].astype(float))))
    assert u_diff < 1e-14, f"U mismatch {u_diff}"
    fused = {k: d169[k] for k in d169.files}
    fused["W"] = d168["W"]
    fused["H2_I"] = d168["H2_I"]
    np.savez(REL / "submission.npz", **fused)

tmp168.unlink()
tmp169.unlink()

# Deterministic ZIP packaging
best_zip = REL / "best.zip"
members = sorted([p for p in REL.rglob("*") if p.is_file() and p.name != "best.zip"])
with zipfile.ZipFile(best_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
    for p in members:
        rel = p.relative_to(REL).as_posix()
        zi = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zout.writestr(zi, p.read_bytes())

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

manifest = {
    "u_diff_168_vs_169": u_diff,
    "zip168_sha256": sha256(ZIP168),
    "zip169_sha256": sha256(ZIP169),
    "fused_submission_sha256": sha256(REL / "submission.npz"),
    "fused_best_zip_sha256": sha256(best_zip),
    "member_count": len(members),
}
(OUT / "fusion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, indent=2))
