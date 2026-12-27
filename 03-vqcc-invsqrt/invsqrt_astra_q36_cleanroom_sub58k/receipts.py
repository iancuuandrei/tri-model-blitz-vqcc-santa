# SPDX-License-Identifier: Apache-2.0
"""Validate the evidence and regenerate the summary with no verifier dependency."""

from pathlib import Path
import math, json, statistics, hashlib, sys

ROOT = Path(__file__).resolve().parent


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def get(f):
    return json.loads(f.read_bytes())


def review(folder, w, require_official):
    p = ROOT / folder
    meta = get(p / "build.json")
    k = sha(p / "invsqrt.kmb")
    t = sha(p / "invsqrt.kmx")
    assert k == meta["kmb_sha256"] and t == meta["kmx_sha256"] and w == meta["Q"] == meta["peak"]
    assert meta["raw_sha256"] == sha(p / "parent.kmx")
    v = get(p / "vqk.json")
    assert (
        v["status"] == "PASS"
        and v["verified_shots"] == 3133452
        and v["circuit_sha256"] == k
        and v["failed_shots"] == 0
    )
    assert v["min_margin_units"] == 62523662 and v["rotation_count"] == 33 and v["t_count"] == 1
    proof = get(p / "measurement_proof.json")
    assert proof["domain"] == 3133452 and proof["kmx_sha256"] == t
    assert proof["measurements"] == proof["external_measurements"] + proof["local_measurements"]
    a = get(p / "alloutcome.json")
    assert (
        a["child"] == t[:12] and a["parent"] == meta["raw_sha256"][:12] and a["n_rows"] == 3133452
    )
    assert a["verdict"] == "EQUIVALENT_ON_ACTIVATING_SAMPLES" and all(
        v["equivalent"] for v in a["runs"]
    )
    assert not a["targets_skipped"] and not a["uncovered_targets"]
    charges = 33 * (0.56 * math.log2((1 << 64) * 33 / (math.pi * 62523662)) + 5.3) / 4
    records = []
    for i, c in enumerate("ABC"):
        f = p / "official" / f"verify_{i}.json"
        if not f.exists():
            continue
        d = get(f)
        call = get(p / "official" / f"command_{i}.json")
        args = call["cmd"]
        assert call["returncode"] == 0 and call["circuit_sha256"] == k
        assert call["salt"] == args[args.index("--salt") + 1] == f"astra-{w}-20261225-{c}"
        assert "--seed" not in args and args[args.index("--n-p") + 1] == "10"
        assert (
            args[args.index("--shots-per-x") + 1] == "64"
            and 1 <= int(args[args.index("--max-workers") + 1]) <= 3
        )
        assert (
            call["engine_sha256"]
            == "c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e"
        )
        assert (
            call["verifier_sha256"]
            == "ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a"
        )
        assert (
            d["status"] == "PASS" and d["verified_shots"] == 200540928 and d["circuit_sha256"] == k
        )
        assert d["num_qubits"] == w and d["t_count"] == 1 and d["rotation_count"] == 33
        assert d["num_ops"] == meta["operations"]
        assert round(d["rotation_eps"] * 33 * (1 << 64) / math.pi) == 62523662
        assert d["worst_error_over_tolerance"] == v["worst_error_over_tolerance"]
        assert abs(d["score"] - w * (d["toffoli_count"] + charges + 0.25)) < 1e-7
        records.append(
            dict(
                salt=call["salt"],
                score=d["score"],
                shots=d["verified_shots"],
                seconds=call["elapsed"],
                toffolis=d["toffoli_count"],
            )
        )
    if require_official:
        assert len(records) == 3, (folder, "incomplete certification")
    summary = dict(
        qubits=w,
        circuit_sha256=k,
        kmx_sha256=t,
        screen_score=v["score"],
        operations=meta["operations"],
        calibrated_rotation_charge=charges,
        direct_t_charge=0.25,
        margin=v["min_margin_units"],
        qhdl_sampled=a["verdict"],
        outcomes=proof["measurements"],
        repair_intervals=proof["conditional_intervals"],
        official_runs=records,
        complete=len(records) == 3,
        total_official_shots=sum(r["shots"] for r in records),
    )
    if len(records) == 3:
        scores = [r["score"] for r in records]
        summary.update(
            mean=statistics.mean(scores),
            worst=max(scores),
            beats_62965_17=max(scores) < 62965.17,
            beats_58597_44=max(scores) < 58597.44,
        )
    return summary


if __name__ == "__main__":
    xs = [
        review("output", 36, "--official" in sys.argv),
        review("q35b", 35, "--official" in sys.argv),
    ]
    for s in xs:
        print(s["qubits"], s["screen_score"], s["total_official_shots"], s.get("mean"))
    result = dict(widths=xs, total_official_shots=sum(v["total_official_shots"] for v in xs))
    (ROOT / "analysis/results.json").write_text(json.dumps(result, indent=2) + "\n")
