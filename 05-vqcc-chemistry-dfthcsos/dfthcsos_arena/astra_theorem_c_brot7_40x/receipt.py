# SPDX-License-Identifier: Apache-2.0
"""Validate a raw default-CLI receipt against the files returned by the verifier run."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from model import GOOGLE, N, HERE, save_json


def sha(path):
    with path.open('rb') as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def finalize(name, label):
    folder = HERE / name
    raw = HERE / (name + ".raw.json")
    data = json.loads(raw.read_text())
    assert data["status"] == "PASS"
    met = data["metrics"]
    res = data["resources"]
    assert met["error_1"] <= .020 and met["error_2"] <= .020
    assert met["Lambda"] > 49 and 3.914898 < met["E_gap"] < .05 * met["Lambda"]
    assert res["angles_qubits"] <= 128 and res["angles_within_cap"]
    with np.load(folder / "submission.npz") as s:
        r,b,c = s["W"].shape
        assert s["angle_words"].shape == (N+r*b,N-1)
        assert s["U"].shape == (r,b,N)
    bits = data["brot"]
    m = SpinFreeData_V1(r,b,c,N,10,bits)
    k2 = m.find_qroam_size_to_minimize_global_temp_ancilla((b-1).bit_length()+11)
    assert k2 == 4
    assert m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations() == res["heuristic_toffoli"]
    assert data["verified_shots"] == (N+r*b)*64
    assert data["toffoli_count"] == res["toffoli"]
    assert data["num_qubits"] == res["qubits"]
    assert data["score"] == data["lambda_eff"] * data["toffoli_count"] * data["num_qubits"]
    assert np.isclose(np.sqrt(met["E_gap"]*(2*met["Lambda"]-met["E_gap"])), data["lambda_eff"],rtol=1.e-13)
    expected = {"submission.npz"} | {f"angle_k_{i}.kmb" for i in range(data["num_circuits"])}
    assert expected == {p.name for p in folder.iterdir()}
    actual = {f"{name}/{p.name}":sha(p) for p in sorted(folder.iterdir())}
    hashes = HERE / (name + ".sha256")
    if hashes.exists():
        verified = {line.split()[1]:line.split()[0] for line in hashes.read_text().splitlines()}
        assert verified == actual
    else:
        hashes.write_text("".join(f"{h}  {n}\n" for n,h in actual.items()))
    # Keep the original CLI stdout unchanged. Additional fields are aliases or
    # derived data, so they live only in this companion file.
    combined = {**data, "raw_receipt_file":raw.name, "raw_receipt_sha256":sha(raw),
                "Q_tot":data["num_qubits"], "T_tot":data["toffoli_count"],
                "speedup_vs_google":GOOGLE / data["score"], "google_reference_score":GOOGLE,
                "shape_R_B_C":[r,b,c], "k2":k2, "Z_POW":0, "sha256":actual}
    save_json(HERE / (label+"_verify_receipt.json"),combined)
    archive = HERE / (label+"_dfthcsos.zip")
    with ZipFile(archive,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(folder.iterdir()):
            z.write(p,"dfthcsos/"+p.name)
    with ZipFile(archive) as z:
        assert set(z.namelist()) == {"dfthcsos/"+p for p in expected}
        for p in expected:
            assert hashlib.sha256(z.read("dfthcsos/"+p)).hexdigest() == actual[name+"/"+p]
    print(json.dumps({k:combined[k] for k in ("status","shape_R_B_C","score","speedup_vs_google","metrics","Q_tot","T_tot","verified_shots","submission_sha256")},indent=2))
    print("Archive SHA-256", sha(archive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder",default="submission")
    parser.add_argument("--label",default="official")
    args = parser.parse_args()
    finalize(args.folder,args.label)
