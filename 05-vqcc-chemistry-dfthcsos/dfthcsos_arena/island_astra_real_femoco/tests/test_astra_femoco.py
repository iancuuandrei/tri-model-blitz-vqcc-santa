# SPDX-License-Identifier: Apache-2.0
"""Tests use the official sample, actual submissions and Google kickmix."""

import io
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra import circuits, reference
from dfthcsos.verify import passes_accuracy
from audit import validate, sha
from check_compiler import check
from model import HERE, SAMPLE, decode, load_sample
from qroam import batch_rows, column_basis
from rotation import optimize, spin

RUN = HERE / "submission_astra_femoco"
S_ref_dfthcsos = 3355599588.3155375
# Inserted from the unmodified final 64-shot command.
S_sub_dfthcsos = 2148007776.136316
SPEEDUP = 1.5621915458571347
FINAL_SHA256 = "d2a311343a2c8b5da7995035c2e365f9eac5dfc2414060aa8d28bd7180894ef7"


def test_scores_and_provenance():
    data = json.loads((HERE / "results_astra_real_femoco.json").read_text())
    first, last = [data["official_reports"][name] for name in ("baseline", "optimized")]
    assert first["score"] == data["S_ref_dfthcsos"] == S_ref_dfthcsos
    assert last["score"] == data["S_sub_dfthcsos"] == S_sub_dfthcsos
    assert last["submission_sha256"] == FINAL_SHA256
    assert (last["toffoli_count"], last["num_qubits"], last["verified_shots"]) == (
        67608,
        663,
        254464,
    )
    assert (last["brot"], last["batch_size"], last["num_circuits"]) == (10, 3, 25)
    assert last["metrics"]["error_1"] == 0.013683271487123429
    assert last["metrics"]["error_2"] == 0.01987433309087236
    assert last["metrics"]["E_gap"] == 3.9152499999981956
    assert last["metrics"]["Lambda"] == 295.2217712066844
    assert last["lambda_eff"] == 47.920819033801905
    assert data["speedup"] == S_ref_dfthcsos / S_sub_dfthcsos == SPEEDUP
    assert SPEEDUP > 1.0 and first["lambda_eff"] > last["lambda_eff"]
    assert last["toffoli_count"] * last["num_qubits"] < first["toffoli_count"] * first["num_qubits"]
    assert last["resources"]["angles_toffoli"] < first["resources"]["angles_toffoli"]
    for label, run, report, name in [
        ("baseline", SAMPLE, first, "baseline.json"),
        ("optimized", RUN, last, "verified.json"),
    ]:
        assert report == json.loads((HERE / "runs" / name).read_text())
        assert validate(report, run) == data[label]["R_B_C"]
        assert passes_accuracy(report["metrics"])
        assert report["num_circuits"] == (75 + report["batch_size"] - 1) // report["batch_size"]
    assert data["submission_files_sha256"] == {p.name: sha(p) for p in RUN.iterdir()}
    assert data["official_sha256"][reference.FCIDUMP_NAME] == reference.FCIDUMP_SHA256
    assert data["official_sha256"][reference.FIXED_SHIFTS_NAME] == reference.FIXED_SHIFTS_SHA256
    for name, value in data["official_sha256"].items():
        assert value == sha(Path(reference.__file__).resolve().parents[1] / name)


def test_recover_with_independent_measurements():
    data = json.loads((HERE / "results_astra_real_femoco.json").read_text())
    report = data["official_reports"]["optimized"]
    with np.load(RUN / "submission.npz") as p:
        assert set(p.files) == {"U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges", "angle_words"}
        for key, x in reference.load_fixed_shifts().items():
            np.testing.assert_array_equal(p[key], x)
        words = p["angle_words"]
        u = decode(words[76:], p["tree_edges"], report["brot"]).reshape(p["U"].shape)
        np.testing.assert_allclose(u, p["U"], atol=5e-14, rtol=0.0)
    fam = circuits.load_circuits(RUN)
    assert len(fam) == report["num_circuits"]
    for circuit, row in zip(fam, data["angle_circuits"], strict=True):
        assert circuit.num_qubits == row["qubits"] <= 128
        assert "Z_POW" not in str(circuit)
        assert row["toffoli"] == circuit.operation_statistics().num_toffoli_like
    observed, layout, tofs = circuits.recover_words_from_circuits(
        fam,
        num_vectors=len(words),
        num_angles=75,
        shots_per_address=3,
        seed=circuits.initial_seed(report["submission_sha256"], "astra-recovery-tests"),
    )
    np.testing.assert_array_equal(observed, words)
    assert layout.brot == report["brot"] and layout.batch_size == report["batch_size"]
    assert tofs == report["resources"]["angles_toffoli"]


def test_rotations_on_sample():
    _, w, h, _ = load_sample()
    w = w[:3, :, :10]
    h = h[:3, :10]
    ww, hh, loss = optimize(w, h, 3)
    v = np.concatenate([w, h[:, None, :]], axis=1)
    vv = np.concatenate([ww, hh[:, None, :]], axis=1)
    np.testing.assert_allclose(v @ v.transpose(0, 2, 1), vv @ vv.transpose(0, 2, 1), atol=2e-13)
    assert all(x >= y - 1e-12 for x, y in zip(loss, loss[1:]))
    a, b = v[:, :, 0], v[:, :, 1]
    aa, bb = spin(a, b)
    best = np.sum(abs(aa), axis=1) ** 2 + np.sum(abs(bb), axis=1) ** 2
    for t in np.linspace(0, np.pi / 2, 1001):
        x = a * np.cos(t) + b * np.sin(t)
        y = b * np.cos(t) - a * np.sin(t)
        assert np.all(best <= np.sum(abs(x), axis=1) ** 2 + np.sum(abs(y), axis=1) ** 2 + 1e-12)


def test_search_cost_model():
    from outer import price

    data = json.loads((HERE / "results_astra_real_femoco.json").read_text())
    report = data["optimized"]
    with np.load(RUN / "submission.npz") as p:
        costs = price(p["W"], report["bits"], report["J"], report["angles_toffoli"])
    assert costs == (report["T_tot"], report["Q_tot"])


def test_real_rows_arbitrary_target():
    sample = np.load(SAMPLE / "submission.npz")["angle_words"]
    rows = next(batch_rows(sample, 12, 4))
    reduced, pivots, ops, offset = column_basis(rows, 48)
    for r, goal in zip(reduced, rows):
        x = sum(((r >> j) & 1) << i for j, i in enumerate(pivots))
        for i, k in ops:
            x ^= ((x >> i) & 1) << k
        assert x ^ offset == goal
    for mode in ("differential", "clean_2swap", "unary"):
        check(rows, 12, 4, mode, 2)
    data = json.loads((HERE / "results_astra_real_femoco.json").read_text())
    b = data["optimized"]["bits"]
    j = data["optimized"]["J"]
    words = np.load(RUN / "submission.npz")["angle_words"]
    for k, rows in enumerate(batch_rows(words, b, j)):
        if k not in (0, data["optimized"]["K"] - 1):
            continue
        mode = data["angle_circuits"][k]["mode"]
        if mode == "four_lane":
            from four_lane import compile_four_lane

            circuit, stats = compile_four_lane(rows, b, j)
            buf = io.BytesIO()
            circuit.to_file(buf, format="kmb")
            assert buf.getvalue() == (RUN / f"angle_k_{k}.kmb").read_bytes()
        else:
            stats = check(rows, b, j, mode, 2)
        assert stats["toffoli"] == data["angle_circuits"][k]["toffoli"]
