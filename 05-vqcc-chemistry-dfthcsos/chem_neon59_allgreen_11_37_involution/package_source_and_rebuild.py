# SPDX-License-Identifier: Apache-2.0
"""Package clean-room Apache-2.0 source.zip and verify byte-identical isolated clean rebuild
of ALL 15 ANGLE_*.kmb files + submission.npz + release/best.zip!
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent
SOURCE_FILES = [
    "involution59.cpp",
    "kmb59.py",
    "compiler_m8.py",
    "build_release59.py",
    "run_wsl_certify59.sh",
    "LICENSE",
    "README.md",
]
GPP = r"C:\Strawberry\c\bin\g++.EXE"
PY = sys.executable


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_source_zip(out_zip: Path):
    with zipfile.ZipFile(out_zip, "w") as zf:
        for name in sorted(SOURCE_FILES):
            src = ROOT / name
            assert src.exists(), f"Missing source file {src}"
            zi = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            zi.create_system = 3
            zi.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            zf.writestr(zi, src.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    print(f"[SOURCE.ZIP] {out_zip} ({out_zip.stat().st_size} bytes) sha256={sha256_file(out_zip)}", flush=True)


def run_isolated_clean_rebuild(src_zip: Path, npz_path: Path, ref_release_dir: Path, receipt_path: Path):
    t0 = time.time()
    tmp_dir = ROOT / "_clean_rebuild_isolated"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    try:
        # 1. Extract ONLY source.zip into fresh isolated directory
        with zipfile.ZipFile(src_zip, "r") as zf:
            members = zf.namelist()
            assert sorted(members) == sorted(SOURCE_FILES), f"Unexpected source.zip members: {members}"
            zf.extractall(tmp_dir)
        assert not (tmp_dir / "involution59.dll").exists(), "Prebuilt DLL found in source.zip!"

        # 2. Compile involution59.dll fresh from involution59.cpp
        t_cpp = time.time()
        cmd_cpp = [
            GPP, "-O3", "-march=native", "-pthread", "-shared",
            "-static", "-static-libgcc", "-static-libstdc++",
            str(tmp_dir / "involution59.cpp"), "-o", str(tmp_dir / "involution59.dll"),
        ]
        subprocess.run(cmd_cpp, check=True)
        cpp_sec = round(time.time() - t_cpp, 2)
        print(f"[CLEAN REBUILD] Compiled fresh involution59.dll in {cpp_sec}s", flush=True)

        # 3. Run build_release59.py from isolated directory into isolated_out/
        iso_out = tmp_dir / "release_out"
        t_bld = time.time()
        cmd_bld = [PY, "-u", str(tmp_dir / "build_release59.py"), str(npz_path), str(iso_out)]
        subprocess.run(cmd_bld, check=True, cwd=str(tmp_dir))
        bld_sec = round(time.time() - t_bld, 2)
        print(f"[CLEAN REBUILD] Built isolated release in {bld_sec}s", flush=True)

        # 4. Byte-for-byte SHA-256 comparison across submission.npz, all 15 angle_k_*.kmb, and best.zip!
        compare_names = ["submission.npz"] + [f"angle_k_{k}.kmb" for k in range(15)] + ["best.zip"]
        comparisons = []
        all_match = True
        for name in compare_names:
            ref_p = ref_release_dir / name
            iso_p = iso_out / name
            assert ref_p.exists() and iso_p.exists(), f"Missing {name}"
            h_ref = sha256_file(ref_p)
            h_iso = sha256_file(iso_p)
            eq = (h_ref == h_iso) and (ref_p.read_bytes() == iso_p.read_bytes())
            if not eq:
                all_match = False
            comparisons.append({
                "file": name,
                "size_bytes": ref_p.stat().st_size,
                "ref_sha256": h_ref,
                "clean_rebuild_sha256": h_iso,
                "byte_identical": eq,
            })
        assert all_match, f"Clean rebuild mismatch! {comparisons}"

        receipt = {
            "status": "BYTE_IDENTICAL_PASS",
            "source_zip": str(src_zip),
            "source_zip_sha256": sha256_file(src_zip),
            "source_members": sorted(SOURCE_FILES),
            "cpp_compile_seconds": cpp_sec,
            "build_seconds": bld_sec,
            "total_seconds": round(time.time() - t0, 2),
            "matched_files": len(comparisons),
            "total_files": len(comparisons),
            "comparisons": comparisons,
        }
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
        print(
            f"[CLEAN REBUILD PASS] {len(comparisons)}/{len(comparisons)} files (submission.npz + 15 KMBs + best.zip) "
            f"BYTE-IDENTICAL! ({receipt['total_seconds']}s)",
            flush=True,
        )
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    npz = Path(sys.argv[1])
    src_zip = ROOT / "source.zip"
    make_source_zip(src_zip)
    run_isolated_clean_rebuild(src_zip, npz, ROOT / "release", ROOT / "verify_logs" / "clean_rebuild.json")
