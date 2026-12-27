# SPDX-License-Identifier: Apache-2.0
"""Check binary submission provenance without relying on a kickmix installation."""
from pathlib import Path
import hashlib
import json
import zipfile

HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parents[1] / "data/official/sample_submission/dfthcsos"
KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower", "tree_edges")


def canonical_digest(folder):
    digest = hashlib.sha256()
    circuits = sorted(folder.glob("angle_k_*.kmb"), key=lambda f: int(f.stem.split("_")[-1]))
    for k, path in enumerate(circuits):
        assert path.name == f"angle_k_{k}.kmb"
        digest.update(path.read_bytes())
    with zipfile.ZipFile(folder / "submission.npz") as archive:
        for name in KEYS:
            digest.update(archive.read(name + ".npy"))
    return digest.hexdigest()


def compare(folder, report):
    info = json.loads(report.read_text())
    actual = canonical_digest(folder)
    assert info["status"] == "PASS"
    assert info["submission_sha256"] == actual
    assert info["score"] == info["lambda_eff"] * info["toffoli_count"] * info["num_qubits"]
    print(folder.name, actual, info["score"])


if __name__ == "__main__":
    compare(SAMPLE, HERE / "runs/baseline.json")
    compare(HERE / "submission_astra_femoco", HERE / "runs/verified.json")
