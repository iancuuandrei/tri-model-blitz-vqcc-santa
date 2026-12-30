# SPDX-License-Identifier: Apache-2.0
"""Reconcile per-file receipts, package the certified-input variant, and price the scenarios."""

from base import *
from dfthcsos.verify import resource_costs, score_from_metrics
from types import SimpleNamespace
import zipfile, math


def package():
    names = ["submission.npz", "tree_edges.npy", "LICENSE", "NOTICE"] + [
        f"angle_k_{i}.kmb" for i in range(15)
    ]
    source = ROOT / "release"
    out = ROOT / "candidate121.zip"
    for name in names:
        if name not in ["NOTICE", "angle_k_10.kmb"]:
            assert (source / name).read_bytes() == (
                D100 / "release" / name
            ).read_bytes()
    (source / "NOTICE").write_bytes(
        (D100 / "release/NOTICE").read_bytes()
        + b"\nV9 #121, Apache-2.0. Batch 10 was rebuilt using two polynomial flags and paired-plane elimination. The other 14 loaders and numerical artifacts are unchanged.\n"
    )
    with zipfile.ZipFile(out, "w") as z:
        for name in names:
            z.writestr(
                zipfile.ZipInfo(name, (2026, 12, 29, 0, 0, 0)),
                (source / name).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    with zipfile.ZipFile(out) as z:
        assert z.namelist() == names and z.testzip() is None
        hashes = {}
        for n in names:
            assert z.read(n) == (source / n).read_bytes()
            hashes[n] = sha(z.read(n))
    return dict(zip=out.name, sha256=sha(out.read_bytes()), members=hashes)


def verified():
    records = {}
    for path in sorted(ROOT.glob("*/audit.json")):
        n = path.parent.name
        z = load(path)
        assert len(z["batches"]) == 4 and len({b["seed"] for b in z["batches"]}) == 4
        assert sum(b["shots_per_address_per_direction"] for b in z["batches"]) == 64
        assert not any(
            z[key]
            for key in [
                "word_errors",
                "selection_errors",
                "scratch_errors",
                "phase_errors",
                "z_pow",
            ]
        )
        assert (
            abs(
                sum(b["total_executed"] for b in z["batches"]) / (128 * z["A"])
                - z["observed_mean_pass"]
            )
            < 1e-8
        )
        assert (
            sum(row["ccx"] + 0.5 * row["ccz_if"] for row in z["records"])
            == z["static_expectation_pass"]
        )
        for row in z["records"]:
            assert (
                sha((ROOT / row["path"]).read_bytes()) == row["sha256"]
                and row["qubits"] <= 128
                and len(row["mutations_rejected"]) >= 9
            )
        if len(z["records"]) == 1:
            with np.load(path.parent / "pair.npz") as data:
                x, y = data["prev"], data["nxt"]
            assert (
                sha((x ^ y).tobytes())
                == z["word_sha256_u8"]
                == z["records"][0]["delta_sha256"]
            )
            if x.any():
                v = load(path.parent / "actual.json")
                assert (
                    v["prev"] == sha(x.tobytes())
                    and v["nxt"] == sha(y.tobytes())
                    and v["sha256"] == row["sha256"]
                )
                assert v["shots_each"] == 64 * z["A"] and v["errors"] == 0
                assert (
                    max(abs(t / v["shots_each"] - row["expected"]) for t in v["totals"])
                    < 0.02
                )
                z["extra_actual_pair"] = v | dict(
                    seeds=list(range(12012, 12016)), repeats_per_seed=16
                )
            z["fixture_sha256"] = sha((path.parent / "pair.npz").read_bytes())
        else:
            assert z["word_sha256_u8"] == sha(read(z["A"]).tobytes())
            assert len(z["records"]) == 15
        records[n] = z
    return records


def price(n, shape, z, metrics):
    folder = ROOT / n
    cs = c.load_circuits(folder)
    res = resource_costs(
        SimpleNamespace(w=np.empty(shape), num_orbitals=76),
        cs,
        7,
        2 * z["observed_mean_pass"],
    )
    v = score_from_metrics(metrics, res)
    m = model(shape, z["static_expectation_pass"], metrics["lambda_eff"])
    assert (
        v == m["score"]
        and res["qubits"] == m["Q"]
        and res["heuristic_toffoli"] == m["T_nl"]
    )
    return m | dict(resources=res, metrics=metrics, score_from_metrics=v)


def projections(records):
    out = {}
    for a, shape in [(1016, (20, 47, 26)), (1021, (15, 63, 28)), (1021, (15, 63, 34))]:
        rows = []
        for r in (30, 24, 20, 16):
            names = [
                f"{p}{a}_{r}"
                for p in ("dynamic", "steer", "joint")
                if f"{p}{a}_{r}" in records
            ]
            n = min(names, key=lambda n: records[n]["static_expectation_pass"])
            cost = records[n]["static_expectation_pass"]
            row = model(shape, 15 * cost)
            row.update(
                circuit=n,
                width=r,
                each=cost,
                limit_lambda_195=195e6 / ((30 * cost + row["T_nl"]) * row["Q"]),
            )
            rows.append(row)
        out["/".join(map(str, shape))] = rows
    return out


def bounds(inp):
    ret = {}
    for shape, lam in [
        ((24, 63, 24), inp["1588"]["chemistry"]["lambda_eff"]),
        ((24, 63, 24), 46.95),
        ((24, 63, 20), 46.95),
        ((32, 47, 20), 46.95),
        ((18, 63, 28), 46.95),
        ((15, 95, 29), inp["1501"]["chemistry"]["lambda_eff"]),
    ]:
        m = model(shape, 0, lam)
        lim = m["limits"]["200"]
        followers = []
        for leaders in range(15):
            left = lim - 320 * leaders
            followers.append(
                dict(
                    leaders=leaders,
                    count=15 - leaders,
                    total_for_followers=left,
                    max_equal_integer=left // (15 - leaders),
                    max_mean=left / (15 - leaders),
                )
            )
        m.update(follower_ceiling_if_320_leader=followers)
        m.pop("score")
        m.pop("pass_cost")
        ret["/".join(map(str, shape)) + "@" + str(lam)] = m
    return ret


def main():
    rec = verified()
    orig = load(D100 / "verify_logs/salt0.json")
    assert orig["submission_sha256"] == rec["original100"]["identity"]
    inputs = load(D115 / "results.json")["inputs"]
    shapes = {
        n: price(
            n,
            (11, 127, 37) if z["A"] == 1473 else (9, 127, 45),
            z,
            orig["metrics"] if z["A"] == 1473 else inputs["1219"]["chemistry"],
        )
        for n, z in rec.items()
        if len(z["records"]) == 15
    }
    assert shapes["original100"]["score"] == orig["score"]
    assert rec["hybrid1219"]["word_sha256_u8"] == load("recovery.json")["word_sha"]
    archive = package()
    for k in ["1501", "1588"]:
        assert sha(Path(inputs[k]["path"]).read_bytes()) == inputs[k]["sha256"]
    f111 = rec["stage1501_16_0"]["details"]["fixture"]
    assert (
        sha(Path(f111["file"]).read_bytes()) == f111["sha256"] and f111["strict_pass"]
    )
    rows = [r for z in rec.values() for r in z["records"]]
    shots = sum(128 * z["A"] * len(z["records"]) for z in rec.values())
    extra = sum(
        2 * z.get("extra_actual_pair", {}).get("shots_each", 0) for z in rec.values()
    )
    build = load("build.json")
    validation = dict(
        cases=len(rec),
        circuits=len(rows),
        unique_kmb=len({q["sha256"] for q in rows}),
        official_circuit_shots=shots,
        additional_direct_circuit_shots=extra,
        mutations_rejected=sum(len(q["mutations_rejected"]) for q in rows),
        max_q=max(q["qubits"] for q in rows),
        z_pow=0,
        errors=0,
        peak_simulation_bytes=max(
            max(v["peak"], v.get("extra_actual_pair", {}).get("peak", 0))
            for v in rec.values()
        ),
        peak_ledger=peak(),
        hard_working_set_bytes=282000000,
        build=build,
        CPU_only=True,
    )
    if Path("rebuild.json").exists():
        rr = load("rebuild.json")
        assert rr["checked"] == {k: len(v["records"]) for k, v in rec.items()}
        validation["rebuild"] = rr
    deps = [
        D103 / "kmb_codec.py",
        D103 / "compile_table.py",
        D103 / "dynamic38.dll",
        D112 / "engines.py",
        D112 / "fold112.py",
        D112 / "follow112.py",
        D112 / "planes112.dll",
        D108 / "native.py",
        D108 / "driver.dll",
        D108 / "window.py",
        D108 / "banks.py",
        D108 / "bench.py",
        D115 / "results.json",
        D100 / "verify_logs/salt0.json",
        OFF / "dfthcsos/verify.py",
        OFF / "dfthcsos/scoreinfra/circuits.py",
        OFF / "dfthcsos/scoreinfra/costs_prepare.py",
        Path(km.__file__),
    ]
    result = dict(
        validation=validation,
        release=archive,
        full_chains=shapes,
        small_projections=projections(rec),
        thresholds=bounds(inputs),
        prior_inputs={k: inputs[k] for k in ["1219", "1501", "1588"]},
        recovered_from_115=load("recovery.json"),
        interpretation="Circuit checks only. Chemistry metrics inherited from named receipts. Synthetic estimates assume unchanged cost inputs. No fresh integral evaluation, WSL or upload. For A=1219 only the #115 circuit family provided the words. Its upstream archive was never opened.",
        dependencies={str(p): sha(p.read_bytes()) for p in deps},
        source_sha256={
            p.name: sha(p.read_bytes())
            for ext in ["*.cpp", "*.py", "*.dll"]
            for p in ROOT.glob(ext)
        },
        cases=rec,
    )
    assert (
        max(validation["peak_simulation_bytes"], build["sampled_peak_sum"], peak())
        < 300000000
    )
    save("results.json", result)
    print(validation)
    for n, z in shapes.items():
        print(n, z["pass_cost"], z["score"], z["limits"])
    for n, rs in result["small_projections"].items():
        print(n, [(r["width"], r["each"], r["pass_cost"], r["score"]) for r in rs])
    print(archive["sha256"])


if __name__ == "__main__":
    main()
