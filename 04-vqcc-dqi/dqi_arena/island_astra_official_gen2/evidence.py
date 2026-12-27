# SPDX-License-Identifier: Apache-2.0
"""Reconcile native compiler statistics, direct verifier reports and extra probes."""

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OFFICIAL = HERE.parents[1] / "data" / "official"
NAME = "dqi_official_gen2"


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(result):
    assert result["status"] == "PASS"
    assert [result[k] for k in ("m", "n", "degree", "r", "verified_shots", "log2_delta")] == [
        4095,
        70,
        12,
        2016,
        102400,
        -128,
    ]
    k = result["phase_errors"] + result["value_errors"]
    if k == 0:
        assert math.isclose(
            result["effective_error_rate"], -math.expm1(-128 * math.log(2) / 102400), rel_tol=1e-14
        )
    eps = result["effective_error_rate"]
    assert eps < 1 / 16
    r = math.log(2) / -math.log(0.5 + 2 * math.sqrt(eps))
    assert math.isclose(
        result["score"], r * result["num_qubits"] ** 2 * result["toffoli_count"], rel_tol=1e-14
    )
    return k


def main():
    report = read(NAME + ".official.json")
    ref = read("reference.official.json")
    build = read(NAME + ".build.json")
    stress = read(NAME + ".stress.json")
    check = read("rebuild.json")
    interior = read("interior.json")
    assert interior["sha256"] == build["sha256"]
    assert sum(interior["failures_by_weight"].values()) == interior["failures"]
    k = validate(report)
    validate(ref)
    assert report["circuit_sha256"] == build["sha256"] == stress["sha256"] == check["sha256"]
    assert digest(HERE / (NAME + ".kmb")) == report["circuit_sha256"]
    assert (HERE / (NAME + ".kmb")).stat().st_size == build["bytes_kmb"]
    assert build == check
    assert sum(build["by_stage"].values()) == report["toffoli_count"]
    assert max(build["peak_by_stage"].values()) == report["num_qubits"]
    for key in ("num_qubits", "num_bits", "num_ops", "max_toffoli_count"):
        assert build[key] == report[key]
    q, t = report["num_qubits"], report["toffoli_count"]
    r = report["repetition_factor"]
    effort = ref["score"] / report["score"]
    proof = dict(
        source="Local, unmodified verify_submission_dqi.py on the official Kickmix binary",
        circuit=NAME + ".kmb",
        Q=q,
        T=t,
        Q_squared_T=q * q * t,
        k=k,
        eps_plus=report["effective_error_rate"],
        R=r,
        score=report["score"],
        speedup_vs_reference=effort,
        verification={
            "workers": 4,
            "reference_workers": 2,
            "seed": "circuit SHA-256, no override",
            "salt": "",
            "batch_size": 256,
            "num_batches": 400,
            "remote_submission": False,
            "verifier_sha256": digest(OFFICIAL / "verifiers/dqi/verify_submission_dqi.py"),
            "kickmix_sha256": digest(OFFICIAL / "kickmix/kickmix.so"),
            "reference_source_sha256": digest(OFFICIAL / "verifiers/dqi/dqi_reference_circuit.py"),
            "reference_input": "data/official/sample_submission/dqi.kmb",
        },
        target={
            "minimum_ratio": 25,
            "achieved": effort >= 25,
            "max_Q_at_fixed_T_and_R": math.floor(math.sqrt(ref["score"] / (25 * t * r))),
            "max_T_at_fixed_Q_and_R": math.floor(ref["score"] / (25 * q * q * r)),
        },
        official=report,
        reference=ref,
        build=build,
        stress=stress,
        forced_interior=interior,
        limitations=[
            "The cubic update handles two zero leading moments followed by a nonzero third moment.",
            "Interior gaps greater than two and late recovery beyond the selected low pivots are not generally supported.",
            "A sampled verifier pass is not a proof over all admissible words.",
        ],
        comparison={},
    )
    for name in ("shifted", "compact"):
        source = (
            HERE
            / "comparisons"
            / (name + (".quick.json" if name == "shifted" else ".official.json"))
        )
        if source.exists():
            trial = read(source)
            if trial["verified_shots"] == 102400:
                validate(trial)
            proof["comparison"][name] = dict(
                official=trial, build=read(HERE / "comparisons" / (name + ".build.json"))
            )
            if name == "compact":
                proof["comparison"][name].update(
                    speedup_vs_reference=ref["score"] / trial["score"],
                    stress=read(HERE / "comparisons/compact.stress.json"),
                )
    (HERE / "results_dqi_official_gen2.json").write_text(
        json.dumps(proof, indent=2) + "\n", encoding="utf-8"
    )
    print(
        {
            key: proof[key]
            for key in ("Q", "T", "k", "eps_plus", "R", "score", "speedup_vs_reference", "target")
        }
    )


if __name__ == "__main__":
    main()
