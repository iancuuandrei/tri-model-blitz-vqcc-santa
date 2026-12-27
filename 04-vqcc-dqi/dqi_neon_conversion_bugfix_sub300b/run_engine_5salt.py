# SPDX-License-Identifier: Apache-2.0
"""Run 5-salt (512,000 shots) kickmix-engine v0.6.0 prescreen with strict SHA-256 & self-check."""
import hashlib, json, sys, time
from pathlib import Path

VER = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi/verify_submission_dqi.py")
KM = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/kickmix/kickmix.so")
SALTS = ["", "neon-proof-A", "neon-proof-B", "neon-proof-C", "neon-proof-D"]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    kmb = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    assert 1 <= threads <= 3
    out_dir.mkdir(parents=True, exist_ok=True)
    assert sha(VER) == "f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65"
    assert sha(KM) == "c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e"

    from kickmix_engine.dqi import DQITask
    from kickmix_engine import __version__, kernel_info

    file_sha = sha(kmb)
    print(f"kickmix-engine {__version__} ({kernel_info()}) | circuit={kmb.name} sha256={file_sha} threads={threads}", flush=True)
    task = DQITask(kmb, verifier_path=str(VER))

    rows = []
    tot_shots = 0
    tot_ve = 0
    tot_pe = 0
    for i, salt in enumerate(SALTS):
        t0 = time.monotonic()
        tag = salt if salt else "default"
        res = task.verify(salt=salt, threads=threads, self_check=2 if i == 0 else 0)
        dt = round(time.monotonic() - t0, 2)
        assert res["circuit_sha256"] == file_sha, (res["circuit_sha256"], file_sha)
        res_out = dict(
            res,
            salt=salt,
            tag=tag,
            engine=__version__,
            kernel=kernel_info(),
            sampler_check=task.self_check_result if i == 0 else None,
            seconds=dt,
        )
        (out_dir / f"engine_{tag}.json").write_text(json.dumps(res_out, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v)) + "\n")
        tot_shots += int(res["verified_shots"])
        tot_ve += int(res["value_errors"])
        tot_pe += int(res["phase_errors"])
        score_b = res["score"] / 1e9
        ratio = 24439.671947119697 / score_b  # baseline 24.44T -> reference ratio
        print(
            f"  [{i+1}/5] salt={salt!r:16s} | {res['status']} | Q={res['num_qubits']} | "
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
        engine=__version__,
        kernel=kernel_info(),
        threads=threads,
        total_shots=tot_shots,
        total_value_errors=tot_ve,
        total_phase_errors=tot_pe,
        mean_T_across_5_salts=sum(r["mean_T"] for r in rows) / len(rows),
        mean_score_B_across_5_salts=sum(r["score_B"] for r in rows) / len(rows),
        worst_score_B=max(r["score_B"] for r in rows),
        best_score_B=min(r["score_B"] for r in rows),
        salts=rows,
    )
    (out_dir / "engine_5salt_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\n5-SALT SUMMARY: {tot_ve}v+{tot_pe}p / {tot_shots} shots | "
        f"mean_T={summary['mean_T_across_5_salts']:.4f} | "
        f"mean_score={summary['mean_score_B_across_5_salts']:.6f}B "
        f"(min={summary['best_score_B']:.6f}B, max={summary['worst_score_B']:.6f}B)",
        flush=True,
    )


if __name__ == "__main__":
    main()
