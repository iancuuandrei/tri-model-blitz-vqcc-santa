"""Finalize evidence.zip and SHA256SUMS.txt after isolated Windows + WSL rebuilds complete."""
import hashlib, json, zipfile
from pathlib import Path

WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k")
OUT = WS / "output"

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 1. Verify all required receipts exist and are consistent
vqk = json.loads((OUT / "vqk.json").read_text())
ao = json.loads((OUT / "alloutcome.json").read_text())
mp = json.loads((OUT / "measurement_proof.json").read_text())
dom = json.loads((OUT / "domain.json").read_text())
cp = json.loads((OUT / "cost_proof.json").read_text())
ap = json.loads((OUT / "affine_proof.json").read_text())
st = json.loads((OUT / "stages.json").read_text())
win = json.loads((OUT / "isolated_rebuild_windows.json").read_text())
wsl = json.loads((OUT / "isolated_rebuild_wsl.json").read_text())

kmb_sha = sha256(OUT / "invsqrt.kmb")
kmx_sha = sha256(OUT / "invsqrt.kmx")
parent_sha = sha256(OUT / "parent.kmx")

assert vqk["status"] == "PASS" and vqk["verified_shots"] == 3133452 and vqk["failed_shots"] == 0
assert vqk["circuit_sha256"] == kmb_sha
assert ao["verdict"] == "EQUIVALENT_ON_ACTIVATING_SAMPLES" and ao["n_rows"] == 3133452
assert not ao["targets_skipped"] and not ao["uncovered_targets"]
assert mp["residual_signs"] == 0 and mp["input_restored"] and mp["scratch_clean"] and mp["domain"] == 3133452
assert mp["kmx_sha256"] == kmx_sha
assert dom["mask_mismatches"] == 0 and dom["phase_mismatches"] == 0 and dom["carry_mismatches"] == 0
assert dom["rows"] == 3133452 and dom["kmx_sha256"] == kmx_sha
assert ap["verified_affine_equalities"] == 6 and ap["rows"] == 3133452 and ap["kmx_sha256"] == kmx_sha
assert cp["expected"] == 1475.0 and cp["kmx_sha256"] == kmx_sha and cp["kmb_sha256"] == kmb_sha
assert win["byte_identical_to_work_cr"] and wsl["byte_identical_to_work_cr"]
assert win["files"]["output/invsqrt.kmb"] == wsl["files"]["output/invsqrt.kmb"] == kmb_sha
assert win["files"]["output/invsqrt.kmx"] == wsl["files"]["output/invsqrt.kmx"] == kmx_sha
assert win["files"]["output/parent.kmx"] == wsl["files"]["output/parent.kmx"] == parent_sha
print("ALL CONSISTENCY ASSERTIONS PASSED!")

# 2. Create evidence.zip containing all verification receipts & proofs
ev_files = [
    "vqk.json",
    "alloutcome.json",
    "qhdl.log",
    "measurement_proof.json",
    "domain.json",
    "cost_proof.json",
    "affine_proof.json",
    "stages.json",
    "build.json",
    "edges.json",
    "isolated_rebuild_windows.json",
    "isolated_rebuild_wsl.json",
]
ev_zip = WS / "evidence.zip"
with zipfile.ZipFile(ev_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for fn in ev_files:
        p = OUT / fn
        assert p.exists(), fn
        zi = zipfile.ZipInfo(fn, date_time=(2026, 12, 27, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(zi, p.read_bytes())
print(f"Created evidence.zip ({len(ev_files)} files, {ev_zip.stat().st_size} bytes, sha256={sha256(ev_zip)}).")

# 3. Write SHA256SUMS.txt
deliverables = [
    "output/invsqrt.kmb",
    "output/invsqrt.kmx",
    "output/parent.kmx",
    "output/build.json",
    "output/stages.json",
    "output/measurement_proof.json",
    "source.zip",
    "evidence.zip",
    "METHOD.md",
]
lines = [f"{sha256(WS / rel)}  {rel}" for rel in deliverables]
(WS / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
print("Wrote SHA256SUMS.txt:")
for ln in lines:
    print(" ", ln)
