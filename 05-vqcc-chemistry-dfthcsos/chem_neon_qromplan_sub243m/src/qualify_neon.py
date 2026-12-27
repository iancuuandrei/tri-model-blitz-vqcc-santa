# SPDX-License-Identifier: Apache-2.0
"""Verify the immutable neon Full-XOR family on 3 independent official salts.
Runs:
  1. Independent deserialization symbolic Full-XOR proof (emit.prove) on all 15 KMBs.
  2. Dead-cell & decoded-U invariance audit against guarded.npz.
  3. Unmodified Google official dfthcsos.verify on 3 distinct salts:
       '', 'fe76-neon-qromplan-a', 'fe76-neon-qromplan-b'
  4. Deterministic packaging of best.zip with SHA-256 manifest and receipt JSON.
"""
import hashlib, json, sys, time, zipfile
from pathlib import Path
import numpy as np

VERIFIERS = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers")
ASTRA = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_8_127_50")
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(VERIFIERS))
sys.path.insert(0, str(ASTRA))
sys.path.insert(0, str(SRC))

from dfthcsos import verify as official
from emit import prove
import kickmix as km
from chem import N, step, decode
from synth import deadmask


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def qualify(folder):
    folder = Path(folder)
    d = dict(np.load(folder / "submission.npz"))
    g = dict(np.load(ASTRA / "guarded.npz"))
    words = d["angle_words"].astype(np.int64)
    w_ref = g["angle_words"].astype(np.int64)
    assert np.all((0 <= words) & (words < 128))
    dead = deadmask(w_ref, g["tree_edges"])
    diff = words != w_ref
    assert not np.any(diff & ~dead), "LIVE CELL CHANGED!"
    u_dec = decode(step * words[N:], d["tree_edges"]).reshape(d["U"].shape)
    max_du = float(np.max(np.abs(u_dec - d["U"])))
    assert max_du < 1e-13, f"U mismatch {max_du}"
    print(f"Dead-cell invariance PASS: {int(diff.sum())} dead words changed, 0 live, max_dU={max_du:.3e}", flush=True)

    delta = words.reshape(len(words), 15, 5).transpose(1, 0, 2).copy()
    delta[1:] ^= delta[:-1]
    family = [folder / f"angle_k_{k}.kmb" for k in range(15)]
    proofs = json.loads(Path(str(folder) + ".proof.json").read_text())
    for k, f in enumerate(family):
        assert sha(f) == proofs["loaders"][k]["sha256"]
        actual = prove(km.Circuit.from_file(f, format="kmb"), delta[k])
        assert all(proofs["loaders"][k][key] == v for key, v in actual.items())
    print("Independent deserialization symbolic Full-XOR proof complete (15/15 PASS)", flush=True)

    family.append(folder / "submission.npz")
    manifest = {f.name: sha(f) for f in family}
    salts = ["", "fe76-neon-qromplan-a", "fe76-neon-qromplan-b"]
    results = []
    for salt in salts:
        start = time.time()
        print("Verifying official dfthcsos salt:", repr(salt), flush=True)
        result = official.verify(folder, salt=salt)
        assert result["status"] == "PASS", result
        assert result["verified_shots"] == len(words) * 64
        assert result["resources"]["angles_toffoli_per_pass"] == proofs["ccx_per_pass"]
        assert result["num_circuits"] == 15 and result["brot"] == 7 and result["batch_size"] == 5
        assert result["resources"]["angles_qubits"] <= 128
        assert result["score"] == result["lambda_eff"] * result["toffoli_count"] * result["num_qubits"]
        assert official.passes_accuracy(result["metrics"])
        results.append(result)
        tag = salt if salt else "default"
        Path(str(folder) + f".{tag}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"  salt={salt!r} PASS score={result['score']:.8f} ccx={result['resources']['angles_toffoli_per_pass']} Q={result['num_qubits']} shots={result['verified_shots']} ({time.time()-start:.1f}s)", flush=True)

    assert all(r["submission_sha256"] == results[0]["submission_sha256"] and r["score"] == results[0]["score"] for r in results)
    assert manifest == {f.name: sha(f) for f in family}

    target = Path(str(folder) + ".zip")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in family:
            info = zipfile.ZipInfo("dfthcsos/" + f.name, (2026, 12, 25, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            z.writestr(info, f.read_bytes())
    with zipfile.ZipFile(target) as z:
        assert len(z.namelist()) == 16 and z.testzip() is None
        assert all(hashlib.sha256(z.read("dfthcsos/" + f)).hexdigest() == v for f, v in manifest.items())

    receipts = dict(
        canonical_sha256=results[0]["submission_sha256"],
        sha256=manifest,
        zip_sha256=sha(target),
        salts=salts,
        total_shots=sum(r["verified_shots"] for r in results),
        ccx_per_pass=proofs["ccx_per_pass"],
        score=results[0]["score"],
        metrics=results[0]["metrics"],
        resources=results[0]["resources"],
        dead_words_changed=int(diff.sum()),
        live_words_changed=0,
        max_decoded_U_delta=max_du,
        official_verifier_sha256=sha(official.__file__),
    )
    Path(str(folder) + ".receipt.json").write_text(json.dumps(receipts, indent=2) + "\n")
    print(f"=== 3-SALT OFFICIAL CERTIFICATION COMPLETE: score={results[0]['score']:.8f}, ccx={proofs['ccx_per_pass']}, zip_sha256={sha(target)} ===", flush=True)


if __name__ == "__main__":
    qualify(sys.argv[1])
