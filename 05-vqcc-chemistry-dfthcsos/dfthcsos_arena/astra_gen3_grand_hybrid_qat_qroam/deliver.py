# SPDX-License-Identifier: Apache-2.0
"""Bind unmodified verifier receipts to the exact archive contents and training provenance."""

import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

from route import decode

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
VERIFIER = PROJECT / "data/official/verifiers/dfthcsos"
GOOGLE = 3355599588.3155375
PREVIOUS = 1915589098.028098
FILENAME = "official_grand_hybrid_dfthcsos.zip"
OFFICIAL_SHA = "0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d"
SYSTEM_SHA = "e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd"
SHIFT_SHA = "7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, d):
    Path(path).write_text(json.dumps(d, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def inspect(name):
    archive = Path(name + ".zip")
    folder = Path(name)
    stage = Path("verify_" + name)
    if not stage.is_dir():
        stage = Path("verify" + name.removeprefix("paired"))
    raw = Path(name + ".raw.json")
    data = load(raw)
    audit = load(name + ".audit.json")
    assert data["status"] == "PASS" and audit["audited"]
    m = data["metrics"]
    r = data["resources"]
    assert m["error_1"] <= 0.020 and m["error_2"] <= 0.020
    assert 3.914898 < m["E_gap"] < 0.05 * m["Lambda"] and m["Lambda"] > 49.0
    assert r["angles_qubits"] <= 128 and r["angles_within_cap"]
    assert r["toffoli"] == data["toffoli_count"] == r["heuristic_toffoli"] + r["angles_toffoli"]
    assert r["qubits"] == data["num_qubits"]
    assert data["score"] == data["lambda_eff"] * data["toffoli_count"] * data["num_qubits"]
    assert np.isclose(
        data["lambda_eff"], np.sqrt(m["E_gap"] * (2 * m["Lambda"] - m["E_gap"])), rtol=1.0e-13
    )
    prog = audit["programs"]
    assert data["num_circuits"] == len(prog) == (74 + data["batch_size"]) // data["batch_size"]
    assert data["num_ops"] == sum(p["ops"] for p in prog)
    assert r["angles_toffoli"] == audit["angles_toffoli"] == 2 * sum(p["toffoli"] for p in prog)
    assert r["angles_qubits"] == max(p["qubits"] for p in prog)
    assert all(
        p["Z_POW"] == 0 and p["addresses"] == 1 << r["angles_selection_qubits"] for p in prog
    )
    paths = [f"angle_k_{i}.kmb" for i in range(len(prog))] + ["submission.npz"]
    assert set(paths) == {t.name for t in stage.iterdir()} == {t.name for t in folder.iterdir()}
    canonical = hashlib.sha256()
    hashes = {}
    with zipfile.ZipFile(archive) as z:
        assert sorted(z.namelist()) == sorted("dfthcsos/" + p for p in paths)
        for p in paths:
            buf = z.read("dfthcsos/" + p)
            assert buf == (folder / p).read_bytes() == (stage / p).read_bytes()
            hashes["dfthcsos/" + p] = hashlib.sha256(buf).hexdigest()
            if p.endswith(".kmb"):
                canonical.update(buf)
            else:
                with zipfile.ZipFile(io.BytesIO(buf)) as params:
                    for k in ("U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges"):
                        canonical.update(params.read(k + ".npy"))
    assert canonical.hexdigest() == data["submission_sha256"]
    with np.load(stage / "submission.npz") as d:
        R, B, C = d["W"].shape
        active = 76 + int((np.abs(d["W"]).max(2) > 0).sum())
        assert d["angle_words"].shape == (76 + R * B, 75)
        assert data["verified_shots"] == 64 * (76 + R * B)
        assert (75 + R * B).bit_length() == r["angles_selection_qubits"]
        assert np.allclose(
            d["U"],
            decode(d["angle_words"][76:], d["tree_edges"], data["brot"]).reshape(R, B, 76),
            atol=2.0e-14,
            rtol=1.0e-13,
        )
        with np.load(VERIFIER / "FeMoCo76o113e.fixed_shifts.npz") as shifts:
            for k in ("H1_I", "Hsym_lower"):
                np.testing.assert_array_equal(d[k], shifts[k])
    # Infer the exponent independently from the recorded temporary register count.
    width = (B - 1).bit_length() + 11
    valid = [
        k
        for k in range(12)
        if (R * C * ((B + (1 << k)) >> k) - 1).bit_length()
        + ((1 << k) - 1) * width
        + max(0, B.bit_length() - 2)
        == r["inner_state_prep_temporary_qubits"]
    ]
    assert valid == [4]
    return dict(
        **data,
        shape_R_B_C=[R, B, C],
        active_addresses=active,
        k2=valid[0],
        speedup_vs_google=GOOGLE / data["score"],
        speedup_vs_previous=PREVIOUS / data["score"],
        google_reference_score=GOOGLE,
        Q_tot=r["qubits"],
        T_tot=r["toffoli"],
        Z_POW=0,
        archive=archive.name,
        archive_sha256=sha(archive),
        raw_receipt_file=raw.name,
        raw_receipt_sha256=sha(raw),
        audit=name + ".audit.json",
        audit_sha256=sha(name + ".audit.json"),
        cli_input_directory=stage.name,
        verifier_sha256=OFFICIAL_SHA,
        fcidump_sha256=SYSTEM_SHA,
        fixed_shifts_sha256=SHIFT_SHA,
        sha256=hashes,
    )


def deliver(names):
    assert sha(VERIFIER / "verify.py") == OFFICIAL_SHA
    assert sha(VERIFIER / "FeMoCo76o113e.fcidump") == SYSTEM_SHA
    assert sha(VERIFIER / "FeMoCo76o113e.fixed_shifts.npz") == SHIFT_SHA
    checked = [inspect(name) for name in names]
    for name, r in zip(names, checked):
        dump(name + ".receipt.json", r)
        print(name, r["score"], r["speedup_vs_google"], r["archive_sha256"], flush=True)
    best = min(checked, key=lambda r: r["score"])
    shutil.copyfile(best["archive"], FILENAME)
    assert sha(FILENAME) == best["archive_sha256"]
    dump(
        "official_verify_receipt.json",
        dict(best, archive=FILENAME, original_archive=best["archive"]),
    )
    experiments = {}
    for k in ("q6", "q7", "q8", "r27", "r29", "r26"):
        path = Path("runs") / (k + ".json")
        if not path.exists():
            continue
        hist = load(path)
        with np.load(path.with_suffix(".npz")) as grid:
            experiments[k] = dict(
                grid_shape=list(grid["w"].shape),
                bits=int(grid["bits"]),
                active_two_body=int((np.max(abs(grid["w"]), 2) > 0).sum()),
                final_discrete_error_2=hist[-1]["error_2"],
                history=path.as_posix(),
            )
    races = {}
    for path in sorted(Path(".").glob("race[0-9]*.json")):
        races[path.name] = [{k: v for k, v in run.items() if k != "programs"} for run in load(path)]
    comparisons = {}
    for path in sorted(Path(".").glob("comparison[0-9]*.json")):
        comparison = load(path)
        candidate = "paired" + path.stem.removeprefix("comparison")
        if candidate not in names:
            continue
        raw = load(candidate + ".raw.json")
        assert comparison["paired_toffoli"] == raw["resources"]["angles_toffoli"]
        assert comparison["KMB_byte_replay"] and len(comparison["programs"]) == raw["num_circuits"]
        comparisons[path.name] = {k: v for k, v in comparison.items() if k != "programs"}
    budgets = {}
    r = best["resources"]
    for factor in (4, 15):
        allowance = GOOGLE / (factor * best["lambda_eff"] * best["Q_tot"]) - r["heuristic_toffoli"]
        budgets[str(factor)] = dict(
            max_angles_at_fixed_metrics=float(allowance),
            max_even_angles_at_fixed_metrics=int(2 * np.floor(allowance / 2))
            if allowance >= 0
            else None,
            required_reduction=float(r["angles_toffoli"] - allowance),
            heuristic_only_score=best["lambda_eff"] * best["Q_tot"] * r["heuristic_toffoli"],
        )
    result = dict(
        reference=GOOGLE,
        target_4x=GOOGLE / 4,
        target_15x=GOOGLE / 15,
        achieved_4x=best["score"] <= GOOGLE / 4,
        achieved_15x=best["score"] <= GOOGLE / 15,
        best_score=best["score"],
        best_speedup=best["speedup_vs_google"],
        archive=FILENAME,
        archive_sha256=sha(FILENAME),
        winner=best["archive"],
        previous_record=PREVIOUS,
        cost_reduction_vs_previous=1 - best["score"] / PREVIOUS,
        official=[{k: v for k, v in r.items() if k != "sha256"} for r in checked],
        numerical_trials=experiments,
        compiler_screens=races,
        compiled_comparisons=comparisons,
        compiled_alternative_widths_26=[
            {k: v for k, v in row.items() if k != "programs"} for row in load("other-widths26.json")
        ]
        if Path("other-widths26.json").exists()
        else [],
        selectcopy_first_circuit_trials={
            path.name: load(path) for path in sorted(Path(".").glob("compiled-race*.json"))
        },
        fixed_configuration_budgets=budgets,
        limits=[
            "Only official entries were scored by the unmodified CLI.",
            "SelectCopy and paired screens are construction-specific cost estimates.",
            "Finite numerical searches do not establish infeasibility.",
        ],
    )
    dump("results_grand_hybrid.json", result)
    Path("submission.sha256").write_bytes(
        "".join(f"{v}  {k}\n" for k, v in best["sha256"].items()).encode("ascii")
    )
    inputs = [
        "../../data/official/verifiers/dfthcsos/" + k
        for k in [
            "verify.py",
            "FeMoCo76o113e.fcidump",
            "FeMoCo76o113e.fixed_shifts.npz",
            "scoreinfra/circuits.py",
            "scoreinfra/costs_prepare.py",
            "scoreinfra/dfthc_math.py",
            "scoreinfra/reference.py",
        ]
    ]
    inputs += [
        "../../data/official/kickmix/kickmix.so",
        "../island_astra_v2_sparseframe/refined.npz",
        "../../moonshot_dfthcsos/femoco_cache.npz",
        "../../moonshot_dfthcsos/femoco_eigh.npz",
    ]
    inputs += [
        "../astra_theorem_c_brot7_40x/" + k
        for k in [
            "official_dfthcsos.zip",
            "lean7_dfthcsos.zip",
            "align.py",
            "model.py",
            "audit_data.py",
        ]
    ]
    Path("INPUTS.sha256").write_bytes("".join(f"{sha(p)}  {p}\n" for p in inputs).encode("ascii"))


def manifest():
    items = [p for p in Path(".").iterdir() if p.is_file() and p.name != "SHA256SUMS"]
    items += (
        list(Path("runs").glob("*.json"))
        + list(Path("runs").glob("*.npz"))
        + list(Path("runs").glob("*.log"))
    )
    Path("SHA256SUMS").write_bytes(
        "".join(f"{sha(p)}  {p.as_posix()}\n" for p in sorted(items)).encode("ascii")
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--manifest"]:
        manifest()
    else:
        if len(sys.argv) < 2:
            raise ValueError("Pass candidate stems such as paired8 paired27 paired26")
        deliver(sys.argv[1:])
        manifest()
