# SPDX-License-Identifier: Apache-2.0
"""Certify a DQI .kmb circuit on Google's UNMODIFIED official verify_submission_dqi.py
across 3 independent salts (307,200 shots total), strictly sequentially with --max-workers 2.
Verifies exact SHA-256 of official verifier and kickmix.so before running.
"""
import hashlib, json, subprocess, sys, time
from pathlib import Path

VER = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi/verify_submission_dqi.py")
KM = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix/kickmix.so")
PY = "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/.venv/bin/python"
SALTS = ["", "neon-proof-A", "neon-proof-B"]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    kmb = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    assert 1 <= workers <= 3
    out_dir.mkdir(parents=True, exist_ok=True)
    ver_sha = sha(VER)
    km_sha = sha(KM)
    assert ver_sha == "f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65", ver_sha
    assert km_sha == "c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e", km_sha
    file_sha = sha(kmb)
    print(f"OFFICIAL UNMODIFIED VERIFIER | circuit={kmb.name} sha256={file_sha} max_workers={workers}", flush=True)

    rows = []
    tot_shots = 0
    tot_ve = 0
    tot_pe = 0
    for i, salt in enumerate(SALTS):
        t0 = time.monotonic()
        tag = salt if salt else "default"
        cmd = [PY, "-uB", str(VER), str(kmb), "--max-workers", str(workers)]
        if salt:
            cmd += ["--salt", salt]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        dt = round(time.monotonic() - t0, 2)
        if proc.returncode != 0:
            print(f"FAILED salt={salt!r}: rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}", flush=True)
            sys.exit(proc.returncode)
        raw_out = proc.stdout.strip()
        # Parse JSON object printed by official verifier
        j_start = raw_out.find("{")
        res = json.loads(raw_out[j_start:])
        assert res["circuit_sha256"] == file_sha, (res["circuit_sha256"], file_sha)
        res_out = dict(res, salt=salt, tag=tag, seconds=dt, verifier_sha256=ver_sha, kickmix_sha256=km_sha)
        (out_dir / f"official_{tag}.json").write_text(json.dumps(res_out, indent=2) + "\n")
        tot_shots += int(res["verified_shots"])
        tot_ve += int(res["value_errors"])
        tot_pe += int(res["phase_errors"])
        score_b = res["score"] / 1e9
        print(
            f"  [{i+1}/3] OFFICIAL salt={salt!r:14s} | {res['status']} | Q={res['num_qubits']} | "
            f"mean_T={res['toffoli_count']:.4f} | err={res['value_errors']}v+{res['phase_errors']}p/{res['verified_shots']} | "
            f"score={score_b:.6f}B ({dt:.1f}s)",
            flush=True,
        )
        rows.append(dict(
            salt=salt, tag=tag, status=res["status"], Q=int(res["num_qubits"]),
            verified_shots=int(res["verified_shots"]),
            value_errors=int(res["value_errors"]), phase_errors=int(res["phase_errors"]),
            mean_T=float(res["toffoli_count"]), score=float(res["score"]), score_B=score_b, seconds=dt,
        ))

    summary = dict(
        circuit=str(kmb),
        sha256=file_sha,
        verifier_sha256=ver_sha,
        kickmix_sha256=km_sha,
        max_workers=workers,
        total_shots=tot_shots,
        total_value_errors=tot_ve,
        total_phase_errors=tot_pe,
        mean_T_across_3_salts=sum(r["mean_T"] for r in rows) / len(rows),
        mean_score_B_across_3_salts=sum(r["score_B"] for r in rows) / len(rows),
        worst_score_B=max(r["score_B"] for r in rows),
        best_score_B=min(r["score_B"] for r in rows),
        salts=rows,
    )
    (out_dir / "official_3salt_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\nOFFICIAL 3-SALT SUMMARY: {tot_ve}v+{tot_pe}p / {tot_shots} shots | "
        f"mean_T={summary['mean_T_across_3_salts']:.4f} | "
        f"mean_score={summary['mean_score_B_across_3_salts']:.6f}B "
        f"(min={summary['best_score_B']:.6f}B, max={summary['worst_score_B']:.6f}B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
