# SPDX-License-Identifier: Apache-2.0
"""Check physical export, the unmodified verifier receipt and stage counts together."""

from pathlib import Path
import hashlib
import json
import math
from count import Counter

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
NAME = "dqi_gen3_zeroforney"
VERIFIER = PROJECT / "data/official/verifiers/dqi/verify_submission_dqi.py"
KICKMIX = PROJECT / "data/official/kickmix/kickmix.so"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate():
    build = read(NAME + ".build.json")
    report = read("official.json")
    reference = read("reference.official.json")
    gen2 = read("gen2.official.json")
    probes = read("stress.json")
    interior = read("interior.json")
    circuit = ROOT / (NAME + ".kmb")
    sha = digest(circuit)
    assert circuit.stat().st_size == build["bytes_kmb"]
    assert (
        sha == build["sha256"] == report["circuit_sha256"] == probes["sha256"] == interior["sha256"]
    )
    assert report["status"] == "PASS", report
    for result in (reference, gen2, report):
        assert [result[k] for k in ("m", "n", "r", "degree", "verified_shots", "log2_delta")] == [
            4095,
            70,
            2016,
            12,
            102400,
            -128,
        ]
        assert math.isclose(
            result["score"],
            result["repetition_factor"] * result["num_qubits"] ** 2 * result["toffoli_count"],
            rel_tol=1e-14,
        )
    d = Counter(12, 35, lambda _: None)
    d.run()
    assert dict(d.cost) == build["by_stage"]
    assert d.peak == build["num_qubits"] == report["num_qubits"]
    assert (
        sum(d.cost.values())
        == build["max_toffoli_count"]
        == report["max_toffoli_count"]
        == report["toffoli_count"]
    )
    assert build["num_ops"] == report["num_ops"] and build["num_bits"] == report["num_bits"]
    assert d.cost["zero Forney"] == 11 * 4095
    k = report["value_errors"] + report["phase_errors"]
    eps = report["effective_error_rate"]
    if k == 0:
        assert math.isclose(eps, -math.expm1(-128 * math.log(2) / 102400), rel_tol=1e-14)
    rep = math.log(2) / -math.log(0.5 + 2 * math.sqrt(eps))
    assert math.isclose(rep, report["repetition_factor"], rel_tol=1e-14)
    official_hashes = {
        Path(p).name: h
        for h, p in (
            s.split(maxsplit=1) for s in (ROOT / "official_sources.sha256").read_text().splitlines()
        )
    }
    for path in (VERIFIER, KICKMIX):
        assert digest(path) == official_hashes[path.name]
    if (ROOT / "resident.build.json").exists():
        assert read("resident.build.json") == build
        assert read("resident.official.json") == report
    return build, report, reference, gen2, probes, interior, official_hashes


def main():
    build, report, reference, gen2, probes, interior, official_hashes = validate()
    ratio = reference["score"] / report["score"]
    cost = report["toffoli_count"]
    q = report["num_qubits"]
    rep = report["repetition_factor"]
    k = report["value_errors"] + report["phase_errors"]
    other = cost - 11 * 4095
    record = {
        **report,
        "failure_count": k,
        "zero_failure_sample": k == 0,
        "reference_score": reference["score"],
        "speedup_vs_google": ratio,
        "speedup_vs_gen2": gen2["score"] / report["score"],
        "reference_receipt": "reference.official.json",
        "gen2_receipt": "gen2.official.json",
        "baseline_provenance": "Reused local Gen 2 verifier receipts, with distinct file-derived samples.",
        "official_cli": "python verify_submission_dqi.py dqi_gen3_zeroforney.kmb --max-workers 4",
        "official_verifier_sha256": official_hashes,
        "official_verified_copy": "resident.build.json"
        if (ROOT / "resident.build.json").exists()
        else NAME + ".build.json",
        "seed_override": None,
        "private_salt_tested": False,
        "max_workers": 4,
        "q_squared_t": q * q * cost,
        "target_checks": {
            "score_below_600_billion": report["score"] < 600e9,
            "ratio_at_least_40": ratio >= 40,
            "width_at_most_1280": q <= 1280,
            "max_integer_t_for_score_below_600_billion_at_measured_q_r": math.ceil(
                600e9 / (rep * q * q)
            )
            - 1,
            "max_integer_q_for_score_below_600_billion_at_measured_t_r": math.ceil(
                math.sqrt(600e9 / (rep * cost))
            )
            - 1,
        },
        "accounting": {
            "search_t": 11 * 4095,
            "search_t_per_position": 11,
            "search_t_saved_vs_gen2": (80 - 11) * 4095,
            "other_t": other,
            "difference_other_t_vs_gen2": other - (gen2["toffoli_count"] - 80 * 4095),
            "total_t_saved_vs_gen2": gen2["toffoli_count"] - cost,
            "compiler": build,
        },
        "separate_tests": {
            "structured_shots": sum(s["shots"] for s in probes["groups"].values()),
            "structured": probes,
            "forced_interior_gaps": interior,
        },
        "source_sha256": {
            str(p.relative_to(ROOT).as_posix()): digest(p)
            for p in sorted([*ROOT.glob("*.py"), *ROOT.glob("tests/*.py"), *ROOT.glob("*.sh")])
        },
    }
    (ROOT / "results_dqi_gen3.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{report['status']}, {k}/{report['verified_shots']} failures, Q={q}, T={cost:g}, S={report['score']}, ratio={ratio:.8f}"
    )


if __name__ == "__main__":
    main()
