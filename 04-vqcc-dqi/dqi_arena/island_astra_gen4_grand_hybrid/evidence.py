# SPDX-License-Identifier: Apache-2.0
"""Check all archived receipts against binaries, compiler counts and probes.

Run in this directory with Python 3.11+. The exported circuits and CLI logs
are inputs to this audit only. No generator imports any of them.
"""

import hashlib
import json
from pathlib import Path
import math
import zipfile


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_groups(groups, digest):
    for group in groups:
        assert group["sha256"] == digest
        assert group["failures"] <= sum(group["errors"].values())
        if group["failures"] == 0:
            assert not any(group["errors"].values())
    return {
        "shots": sum(g["shots"] for g in groups),
        "failures": sum(g["failures"] for g in groups),
        "by_set": [dict(shots=g["shots"], failures=g["failures"]) for g in groups],
    }


def receipt(folder, stem):
    log = read(folder / "official_certificate.log")
    digest = sha(folder / (stem + ".kmb"))
    compiler = read(folder / (stem + ".build.json"))
    rebuilt = read(folder / "rebuild.json")
    assert log["status"] == "PASS" and log["verified_shots"] == 102400
    assert (log["m"], log["n"], log["degree"], log["r"], log["log2_delta"]) == (
        4095,
        70,
        12,
        2016,
        -128,
    )
    assert log["circuit_sha256"] == digest == compiler["sha256"] == rebuilt["sha256"]
    assert (
        compiler["bytes_kmb"] == rebuilt["bytes_kmb"] == (folder / (stem + ".kmb")).stat().st_size
    )
    assert "Rebuild matched the on-disk binary." in (folder / "rebuild.log").read_text()
    assert compiler["by_stage"] == rebuilt["by_stage"]
    assert compiler["num_ops"] == log["num_ops"] == rebuilt["num_ops"]
    assert not (folder / "official.stderr").read_text().strip()
    q = log["num_qubits"]
    t = log["toffoli_count"]
    assert t == int(t) == log["max_toffoli_count"] == sum(compiler["by_stage"].values())
    assert (
        q
        == compiler["num_qubits"]
        == rebuilt["num_qubits"]
        == max(rebuilt["peak_by_stage"].values())
    )
    ops = log["shot_operation_counts"]
    assert sum(ops.get(k, 0) for k in ("CCX", "CCZ", "CSWAP")) == t * 102400
    eps = log["effective_error_rate"]
    repetition = math.log(2) / -math.log(0.5 + 2 * math.sqrt(eps))
    assert math.isclose(repetition, log["repetition_factor"], rel_tol=1e-14)
    if not log["value_errors"] + log["phase_errors"]:
        assert math.isclose(-math.expm1(-128 * math.log(2) / 102400), eps, abs_tol=1e-14)
    raw = q * q * int(t)
    assert math.isclose(raw * repetition, log["score"], rel_tol=1e-14)
    reduced = read(folder / "scaled.json")
    assert [(g["code"], g["shots"], g["failures"]) for g in reduced] == [
        ([15, 9, 7], 4096, 0),
        ([63, 53, 11], 4096, 0),
    ]
    stress = None
    if folder.name == "cubic":
        probes = read(folder / "probes.json")
        assert probes["sha256"] == digest
        cases = probes["groups"]
        smoke = cases["smoke"]
        groups = [cases[k] for k in ("original", "forward", "reverse", "internal")]
    else:
        smoke = read(folder / "smoke.json")
        assert smoke["sha256"] == digest
        groups = [
            read(folder / "interior.json"),
            *read(folder / "depth.json"),
            read(folder / "internal_gaps.json"),
        ]
        stress_log = read(folder / "stress.json")
        assert stress_log["sha256"] == digest
        cases = list(stress_log["groups"].values())
        stress = {
            "shots": sum(g["shots"] for g in cases),
            "errors": sum(v for g in cases for k, v in g.items() if k.endswith("_errors")),
        }
        assert stress == {"shots": 928, "errors": 0}
    assert [g["shots"] for g in groups] == [256, 132, 132, 132]
    assert smoke["shots"] == 64 and smoke["failures"] == 0 and not any(smoke["errors"].values())
    gaps = verify_groups(groups, digest)
    if folder.name != "fixed":
        assert gaps["failures"] == 0
    return dict(
        **log,
        q_squared_t=raw,
        speedup_vs_google=REFERENCE / log["score"],
        speedup_vs_gen3=PREVIOUS / log["score"],
        bytes_kmb=compiler["bytes_kmb"],
        zero_failure_sample=(log["value_errors"] + log["phase_errors"] == 0),
        rebuilt_sha256=rebuilt["sha256"],
        scaled=reduced,
        smoke=smoke,
        gap_tests=gaps,
        structured_tests=stress,
        by_stage=compiler["by_stage"],
        peak_by_stage=rebuilt["peak_by_stage"],
    )


REFERENCE = read("reference.official.json")["score"]
PREVIOUS = read("gen3.official.json")["score"]


def main():
    key = "dqi_gen4_grand_hybrid"
    final = receipt(Path("."), key)
    fixed = receipt(Path("fixed"), "dqi_gen4_fixed")
    cubic = receipt(Path("cubic"), "dqi_gen4_cubic")
    dependencies = {
        Path(row.split(maxsplit=1)[1]).name: row.split()[0]
        for row in Path("official_sources.sha256").read_text().splitlines()
    }
    assert len(dependencies) == 2
    assert "OK" in Path("tests.log").read_text().splitlines()
    q = final["num_qubits"]
    t = final["toffoli_count"]
    budget = REFERENCE / 45 / final["repetition_factor"]
    result = dict(
        **final,
        reference_score=REFERENCE,
        gen3_score=PREVIOUS,
        official_cli="python verify_submission_dqi.py dqi_gen4_grand_hybrid.kmb --max-workers 4",
        seed_override=None,
        salt_override=None,
        private_salt_tested=False,
        uploaded=False,
        max_workers=4,
        OMP_NUM_THREADS=2,
        dependencies=dependencies,
        gap_test_order=["original", "forward", "reverse", "fixed_chart_inverse"],
        variants={"fixed": fixed, "cubic": cubic},
        targets=dict(
            speedup_at_least_45=final["speedup_vs_google"] >= 45,
            score_at_most_540_billion=final["score"] <= 540e9,
            width_at_most_1140=q <= 1140,
            toffolis_at_most_320000=t <= 320000,
            max_t_at_45x_measured_q=math.floor(budget / q**2),
            max_q_at_45x_measured_t=math.floor(math.sqrt(budget / t)),
        ),
    )
    archive_inputs = sorted(
        [
            p
            for p in Path(".").rglob("*")
            if p.is_file()
            and p.suffix in (".py", ".sh", ".md", ".log", ".json", ".sha256", ".stderr")
            and p.name not in ("results_dqi_gen4.json", "expected.sha256", "source.sha256")
            and (p.parent == Path(".") or p.parts[0] in ("tests", "fixed", "cubic"))
        ]
    )
    archive_inputs.extend([Path("LICENSE"), Path("NOTICE")])
    result["source_and_receipt_sha256"] = {p.as_posix(): sha(p) for p in archive_inputs}
    out = Path("results_dqi_gen4.json")
    out.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    expected = Path("expected.sha256")
    expected.write_bytes(
        "".join(
            f"{r['circuit_sha256']}  {f}\n"
            for r, f in [
                (final, key + ".kmb"),
                (fixed, "fixed/dqi_gen4_fixed.kmb"),
                (cubic, "cubic/dqi_gen4_cubic.kmb"),
            ]
        ).encode()
    )
    archive_inputs.extend([out, expected])
    zip_path = Path("dqi_gen4_source.zip")
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path in sorted(archive_inputs):
            info = zipfile.ZipInfo(path.as_posix(), (2026, 12, 25, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if path.suffix == ".sh" else 0o100644) << 16
            archive.writestr(
                info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
            )
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.testzip() is None
        assert all(archive.read(p.as_posix()) == p.read_bytes() for p in archive_inputs)
        assert not any(n.endswith(".kmb") for n in archive.namelist())
    Path("source.sha256").write_bytes(f"{sha(zip_path)}  {zip_path.name}\n".encode())
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "status",
                    "score",
                    "num_qubits",
                    "toffoli_count",
                    "q_squared_t",
                    "speedup_vs_google",
                    "speedup_vs_gen3",
                    "circuit_sha256",
                    "gap_tests",
                    "targets",
                )
            },
            indent=2,
        )
    )
    print("Source archive", len(archive_inputs), "files", sha(zip_path))


if __name__ == "__main__":
    main()
