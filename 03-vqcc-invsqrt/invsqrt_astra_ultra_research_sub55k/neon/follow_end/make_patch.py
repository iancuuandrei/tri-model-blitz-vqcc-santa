import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import difflib
import hashlib
from pathlib import Path

FOLLOW_END = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end")
BASE = FOLLOW_END / "base"
WORK = FOLLOW_END / "work"

changed = []
for p in sorted(BASE.rglob("*")):
    if p.is_dir():
        continue
    rel = p.relative_to(BASE)
    wp = WORK / rel
    assert wp.exists(), f"Missing in work: {rel}"
    if p.read_bytes() != wp.read_bytes():
        changed.append(rel)

print("Modified source files vs clean base/:", [str(r) for r in changed])
assert sorted(str(r) for r in changed) == ["endpoint.py", "router.py", "scale.py", "shear.py"], changed

patch_lines = []
for rel in changed:
    a = (BASE / rel).read_text(encoding="utf-8").splitlines(keepends=True)
    b = (WORK / rel).read_text(encoding="utf-8").splitlines(keepends=True)
    diff = difflib.unified_diff(a, b, fromfile=f"a/{rel.as_posix()}", tofile=f"b/{rel.as_posix()}", n=3)
    patch_lines.extend(diff)

patch_path = FOLLOW_END / "end_opt.patch"
patch_text = "".join(patch_lines)
patch_path.write_text(patch_text, encoding="utf-8", newline="\n")
print(f"Wrote {patch_path} ({len(patch_text)} bytes, sha256={hashlib.sha256(patch_path.read_bytes()).hexdigest()})")
