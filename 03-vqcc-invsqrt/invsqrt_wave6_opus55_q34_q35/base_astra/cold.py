# SPDX-License-Identifier: Apache-2.0
"""Build a second time from an isolated source extraction with no KMB or KMX files."""

import hashlib, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
from receipts import ROOT, sha


def main():
    archive = ROOT / "invsqrt_source.zip"
    tmp = ROOT / "tmp"
    tmp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="source-test-", dir=tmp) as d:
        wd = Path(d)
        with zipfile.ZipFile(archive) as z:
            assert all((wd / name).resolve().is_relative_to(wd) for name in z.namelist())
            assert not any(name.lower().endswith((".kmx", ".kmb")) for name in z.namelist())
            z.extractall(wd)
        for line in (wd / "MANIFEST.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            assert sha(wd / name) == digest
        env = dict(
            os.environ,
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            TMPDIR=str(wd / "tmp"),
            TMP=str(wd / "tmp"),
            TEMP=str(wd / "tmp"),
            THREADS="1",
        )
        env.pop("PYTHONPATH", None)
        (wd / "tmp").mkdir()
        report = {
            "input_kmb_files": 0,
            "input_kmx_files": 0,
            "source_zip": sha(archive),
            "builds": [],
        }
        for path, command in [("output", ["build.py"]), ("q35b", ["narrow35.py", "q35b"])]:
            subprocess.run([sys.executable, "-B", *command], check=True, cwd=wd, env=env)
            subprocess.run(["bash", "check.sh", path], check=True, cwd=wd, env=env)
            summary = {"folder": path}
            for f in ("parent.kmx", "invsqrt.kmx", "invsqrt.kmb"):
                assert (wd / path / f).read_bytes() == (ROOT / path / f).read_bytes()
                summary[f] = sha(wd / path / f)
            v = json.loads((wd / path / "vqk.json").read_text())
            assert v["status"] == "PASS" and v["verified_shots"] == 3133452
            summary["verified_inputs"] = v["verified_shots"]
            report["builds"].append(summary)
        report["byte_identical"] = True
        (ROOT / "analysis/rebuild.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
