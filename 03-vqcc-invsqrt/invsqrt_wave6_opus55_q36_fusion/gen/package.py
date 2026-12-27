# SPDX-License-Identifier: Apache-2.0
"""Make a compact reproducible source kit and a separate circuit and evidence distribution."""

from pathlib import Path
import hashlib, json, zipfile
from receipts import ROOT, sha, review


def include_source():
    result = list(ROOT.glob("*.py")) + [
        ROOT / q
        for q in (
            "LICENSE",
            "NOTICE",
            "README.md",
            "ANGLE_PROOF.md",
            "METHOD.md",
            "reproduce.sh",
            "check.sh",
            "expected.sha256",
        )
    ]
    result += [q for q in (ROOT / "vendor").iterdir() if q.suffix in (".py", ".json")]
    result += [q for q in (ROOT / "LICENSES").rglob("*") if q.is_file()]
    result += [
        ROOT / "analysis" / q
        for q in (
            "angles_0132n.json",
            "oriented135.json",
            "grouped.json",
            "lift.json",
            "signs.json",
            "cover35.json",
            "angle_certificate.json",
            "angle_proof_check.json",
        )
    ]
    assert all(f.is_file() and f.suffix not in (".kmx", ".kmb") for f in result)
    return sorted(result)


def evidence():
    result = [
        ROOT / "analysis" / q
        for q in ("audit.json", "results.json", "rebuild.json", "row7.kmx", "widths.json")
    ]
    for f in ("output", "q35b"):
        p = ROOT / f
        result.extend(
            p / q
            for q in (
                "invsqrt.kmb",
                "invsqrt.kmx",
                "parent.kmx",
                "build.json",
                "vqk.json",
                "alloutcome.json",
                "qhdl.log",
                "measurement_proof.json",
                "official/summary.json",
            )
        )
        for i in range(3):
            result.extend(
                (
                    p / "official" / f"command_{i}.json",
                    p / "official" / f"verify_{i}.json",
                    p / "official" / f"verify_{i}.stderr",
                )
            )
        if (p / "official/affinity.txt").exists():
            result.append(p / "official/affinity.txt")
    return sorted(result)


def package(name, paths):
    f = ROOT / name
    files = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in paths}
    assert len(files) == len(paths)
    files["MANIFEST.sha256"] = "".join(
        hashlib.sha256(v).hexdigest() + "  " + n + "\n" for n, v in sorted(files.items())
    ).encode()
    with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path, body in sorted(files.items()):
            info = zipfile.ZipInfo(path, (2026, 12, 25, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if path.endswith(".sh") else 0o100644) << 16
            z.writestr(info, body, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None
        assert all(z.read(k) == b for k, b in files.items())
    f.with_suffix(f.suffix + ".sha256").write_text(sha(f) + "  " + name + "\n", newline="\n")
    print(name, len(files), sha(f), flush=True)


if __name__ == "__main__":
    import sys

    package("invsqrt_source.zip", include_source())
    if "--source-only" not in sys.argv:
        reports = [review("output", 36, True), review("q35b", 35, True)]
        assert all(q["total_official_shots"] == 601622784 for q in reports)
        summary = json.loads((ROOT / "analysis/results.json").read_text())
        assert summary["widths"] == reports and summary["total_official_shots"] == 1203245568
        rebuilt = json.loads((ROOT / "analysis/rebuild.json").read_text())
        assert rebuilt["source_zip"] == sha(ROOT / "invsqrt_source.zip")
        assert (
            rebuilt["byte_identical"]
            and rebuilt["input_kmb_files"] == rebuilt["input_kmx_files"] == 0
        )
        signals = json.loads((ROOT / "analysis/widths.json").read_text())
        assert signals["margin"] == 62523662 and signals["worst_x"] == 2736
        for obs, rebuilt_row, result in zip(
            signals["widths"], rebuilt["builds"], reports, strict=True
        ):
            assert obs["qubits"] == result["qubits"]
            assert obs["kmx"] == rebuilt_row["invsqrt.kmx"] == result["kmx_sha256"]
            assert rebuilt_row["invsqrt.kmb"] == result["circuit_sha256"]
            assert obs["rows"] == rebuilt_row["verified_inputs"] == 3133452
            assert obs["mask_mismatches"] == obs["phase_mismatches"] == 0
            assert obs["observables"] == 33 and obs["measured_variables"] == result["outcomes"]
            folder = ROOT / rebuilt_row["folder"]
            assert sha(folder / "parent.kmx") == rebuilt_row["parent.kmx"]
            official = json.loads((folder / "official/summary.json").read_text())
            assert (
                official["complete"] and official["total_shots"] == result["total_official_shots"]
            )
            assert (
                official["score_max"] == result["worst"]
                and official["score_mean"] == result["mean"]
            )
        audit = json.loads((ROOT / "analysis/audit.json").read_text())
        assert audit["kernel"]["roundtrip_sha256"] == sha(ROOT / "analysis/row7.kmx")
        assert audit["window_totals"]["maximum_savings_at_fixed_cuts"] == 78.5
        package("invsqrt_source_and_evidence.zip", include_source() + evidence())
