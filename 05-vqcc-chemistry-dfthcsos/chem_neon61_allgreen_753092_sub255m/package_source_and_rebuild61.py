# SPDX-License-Identifier: Apache-2.0
"""Package clean-room Apache-2.0 `source.zip` (pure source only: ZERO DLLs, ZERO gate lists,
ZERO saved matrices/circuits, ZERO guarded.npz) and execute an isolated clean rebuild verifying
100% byte-identical SHA-256 across all 17 release artifacts (submission.npz, angle_k_0..14.kmb, best.zip).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

WS = Path(__file__).resolve().parent
ORIG_NPZ = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz")
FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)

SOURCE_FILES = [
    "LICENSE",
    "README.md",
    "involution61.cpp",
    "kmb61.py",
    "dead_bipartite61.py",
    "compiler61.py",
    "build_release61.py",
    "audit_zip61.py",
    "run_wsl_certify61.sh",
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    t0 = time.time()
    # Normalize run_wsl_certify61.sh to pure LF line endings
    sh_path = WS / "run_wsl_certify61.sh"
    sh_bytes = sh_path.read_bytes().replace(b"\r\n", b"\n")
    sh_path.write_bytes(sh_bytes)

    # 1. Package pure clean-room source.zip with fixed timestamps
    src_zip = WS / "source.zip"
    with zipfile.ZipFile(src_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in SOURCE_FILES:
            p = WS / name
            assert p.exists(), f"Missing source file {name}"
            raw = p.read_bytes()
            if name.endswith(".sh"):
                raw = raw.replace(b"\r\n", b"\n")
            zi = zipfile.ZipInfo(name, date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, raw)

    # Verify source.zip contains ONLY pure clean-room source (no .dll, .so, .kmb, .npz, .json)
    with zipfile.ZipFile(src_zip, "r") as zf:
        names = zf.namelist()
        assert names == SOURCE_FILES, f"Unexpected source.zip entries: {names}"
        for n in names:
            assert not n.endswith((".dll", ".so", ".kmb", ".npz", ".json", ".zip"))
    src_zip_sha = sha256_file(src_zip)
    print(f"[PACKAGED] source.zip ({src_zip.stat().st_size:,} bytes, {len(SOURCE_FILES)} files, sha256={src_zip_sha})", flush=True)

    # 2. Extract source.zip into a fresh isolated temp directory, compile DLL from scratch, rebuild release!
    tmp_root = Path(tempfile.mkdtemp(prefix="neon61_clean_rebuild_"))
    try:
        src_dir = tmp_root / "src"
        out_dir = tmp_root / "rebuilt_release"
        src_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src_zip, "r") as zf:
            zf.extractall(src_dir)

        dll_out = src_dir / "involution61.dll"
        print(f"[REBUILD] Compiling involution61.dll from scratch in {src_dir} ...", flush=True)
        cmd_cc = [
            "g++", "-O3", "-march=native", "-shared", "-pthread", "-static",
            "-o", str(dll_out), str(src_dir / "involution61.cpp"),
        ]
        subprocess.run(cmd_cc, check=True)
        assert dll_out.exists()

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        print(f"[REBUILD] Running build_release61.py from read-only Target A submission.npz ...", flush=True)
        cmd_build = [
            sys.executable, "-u", str(src_dir / "build_release61.py"),
            "--input", str(ORIG_NPZ), "--out", str(out_dir), "--threads", "8",
        ]
        subprocess.run(cmd_build, env=env, check=True)

        # 3. Compare ALL 17 release artifacts byte-for-byte!
        rel_dir = WS / "release"
        targets = ["submission.npz"] + [f"angle_k_{k}.kmb" for k in range(15)] + ["best.zip"]
        matches = []
        all_ok = True
        for name in targets:
            h_orig = sha256_file(rel_dir / name)
            h_reb = sha256_file(out_dir / name)
            eq = (h_orig == h_reb)
            all_ok = all_ok and eq
            matches.append({"file": name, "release_sha256": h_orig, "rebuilt_sha256": h_reb, "byte_identical": eq})
            print(f"  [{'MATCH' if eq else 'DIFF '}] {name:16s}: {h_orig}", flush=True)

        assert all_ok, "Byte-identical rebuild check FAILED!"

        report = {
            "source_zip_sha256": src_zip_sha,
            "source_zip_bytes": src_zip.stat().st_size,
            "source_files": SOURCE_FILES,
            "isolated_dir": str(tmp_root),
            "files_compared": len(targets),
            "files_byte_identical": sum(1 for m in matches if m["byte_identical"]),
            "all_byte_identical": all_ok,
            "elapsed_s": round(time.time() - t0, 2),
            "matches": matches,
        }
        out_log = WS / "verify_logs" / "clean_rebuild.json"
        out_log.parent.mkdir(parents=True, exist_ok=True)
        out_log.write_text(json.dumps(report, indent=2))
        print(f"\n[CLEAN REBUILD 17/17 BYTE-IDENTICAL PASS] saved {out_log} ({time.time()-t0:.1f}s)!", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
