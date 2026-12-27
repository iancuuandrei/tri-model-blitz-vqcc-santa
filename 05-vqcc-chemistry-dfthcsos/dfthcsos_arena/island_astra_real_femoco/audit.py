# SPDX-License-Identifier: Apache-2.0
"""Create a reproducible manifest only after both official CLI runs passed."""

from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import scipy
import kickmix
from dfthcsos.scoreinfra import circuits, reference
from model import SAMPLE, HERE

RUN = HERE / "submission_astra_femoco"
VER = Path(reference.__file__).resolve().parents[1]


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def validate(report, folder):
    with np.load(folder / "submission.npz") as data:
        shape = list(data["W"].shape)
        tree = data["tree_edges"]
    family = circuits.load_circuits(folder)
    digest = circuits.submission_sha256(family, folder / "submission.npz", tree)
    assert digest == report["submission_sha256"]
    assert report["status"] == "PASS"
    assert report["verified_shots"] == 64 * (76 + shape[0] * shape[1])
    assert report["resources"]["angles_qubits"] <= 128
    assert report["metrics"]["Lambda"] > 49 and report["metrics"]["E_gap"] > 3.914898
    assert report["metrics"]["error_1"] <= 0.02 and report["metrics"]["error_2"] <= 0.02
    assert report["score"] == report["lambda_eff"] * report["toffoli_count"] * report["num_qubits"]
    return shape


def summary(report, shape):
    metrics = report["metrics"]
    return dict(
        R_B_C=shape,
        lambda_eff=report["lambda_eff"],
        Lambda=metrics["Lambda"],
        E_gap=metrics["E_gap"],
        T_tot=report["toffoli_count"],
        Q_tot=report["num_qubits"],
        eps_1=metrics["error_1"],
        eps_2=metrics["error_2"],
        bits=report["brot"],
        J=report["batch_size"],
        K=report["num_circuits"],
        angles_toffoli=report["resources"]["angles_toffoli"],
        angles_qubits=report["resources"]["angles_qubits"],
    )


def main():
    def read(name):
        return json.loads((HERE / "runs" / name).read_text())

    baseline = read("baseline.json")
    result = read("verified.json")
    bshape = validate(baseline, SAMPLE)
    shape = validate(result, RUN)
    assert baseline["score"] > result["score"]
    assert result["lambda_eff"] < baseline["lambda_eff"]
    files = sorted(p for p in RUN.iterdir() if p.is_file())
    angles = read("submission_astra_femoco-circuits.json")
    assert result["resources"]["angles_toffoli"] == 2 * sum(e["toffoli"] for e in angles)
    assert result["resources"]["angles_qubits"] == max(e["qubits"] for e in angles)
    source = [
        VER / "verify.py",
        *sorted((VER / "scoreinfra").glob("*.py")),
        reference.PACKAGED_FCIDUMP,
        reference.PACKAGED_FIXED_SHIFTS,
    ]
    s0, s1 = baseline["score"], result["score"]
    data = {
        "system": reference.SYSTEM,
        "score_definition": "lambda_eff * T_tot * Q_tot",
        "S_ref_dfthcsos": s0,
        "S_sub_dfthcsos": s1,
        "speedup": s0 / s1,
        "score_reduction_percent": 100 * (1 - s1 / s0),
        "baseline": summary(baseline, bshape),
        "optimized": summary(result, shape),
        "official_reports": {"baseline": baseline, "optimized": result},
        "angle_circuits": angles,
        "shots_per_address": 64,
        "Z_POW": 0,
        "verify_commands": [
            'python "$VERIFY" "$SAMPLE"',
            'python "$VERIFY" submission_astra_femoco',
        ],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "official_sha256": {str(path.relative_to(VER)): sha(path) for path in source},
        "kickmix_sha256": sha(kickmix.__file__),
        "submission_files_sha256": {p.name: sha(p) for p in files},
    }
    path = HERE / "results_astra_real_femoco.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(s0, s1, s0 / s1, result["submission_sha256"])


if __name__ == "__main__":
    main()
