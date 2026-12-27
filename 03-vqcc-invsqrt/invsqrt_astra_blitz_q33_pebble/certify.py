# SPDX-License-Identifier: Apache-2.0
"""Verify a frozen build with the competition verifier and binary module as supplied."""

import hashlib, json, os, sys, subprocess, statistics, time
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
BASE = Path(os.environ.get("VQCC_BASE", ROOT.parents[1]))
ENGINE = BASE / "data/official/kickmix/kickmix.so"
VERIFY = BASE / "data/official/verifiers/invsqrt/verify_submission_invsqrt.py"
ENGINE_SHA = "c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e"
VERIFY_SHA = "ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def get(p):
    return json.loads(p.read_bytes())


def put(p, d):
    p.write_text(json.dumps(d, indent=2) + "\n")


def main():
    if len(sys.argv)<3:raise SystemExit('certify.py CANDIDATE_DIR INDEPENDENT_REBUILD_DIR')
    out=(ROOT/sys.argv[1]).resolve()
    rebuild=(ROOT/sys.argv[2]).resolve()
    assert out!=rebuild and out.is_relative_to(ROOT) and rebuild.is_relative_to(ROOT)
    width=get(out/'build.json')['Q']
    assert 32<=width<=35
    f = out / "invsqrt.kmb"
    digest = sha(f)
    cpus = sorted(os.sched_getaffinity(0))[:2]
    os.sched_setaffinity(0, cpus)
    assert len(cpus)==2 and sha(ENGINE) == ENGINE_SHA and sha(VERIFY) == VERIFY_SHA
    assert digest == get(out / "build.json")["kmb_sha256"] == sha(rebuild / "invsqrt.kmb")
    assert sha(out / "invsqrt.kmx") == sha(rebuild / "invsqrt.kmx")
    check = get(out / "vqk.json")
    assert (
        check["status"] == "PASS"
        and check["score"] < 58597
        and check["verified_shots"] == 3133452
        and check["circuit_sha256"] == digest
    )
    ao = get(out / "alloutcome.json")
    assert ao["n_rows"] == 3133452 and ao["verdict"] == "EQUIVALENT_ON_ACTIVATING_SAMPLES"
    assert (
        ao["child"] == sha(out / "invsqrt.kmx")[:12]
        and ao["parent"] == sha(out / "parent.kmx")[:12]
    )
    assert not ao["targets_skipped"] and not ao["uncovered_targets"]
    env = dict(
        os.environ,
        PYTHONPATH=str(ENGINE.parent),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TMPDIR=str(ROOT / "tmp"),
        TMP=str(ROOT / "tmp"),
        TEMP=str(ROOT / "tmp"),
    )
    env.pop("PYTHONHOME", None)
    exe = sys.executable
    location = subprocess.check_output(
        [exe, "-B", "-c", "import kickmix;print(kickmix.__file__)"], env=env, text=True, cwd=ROOT
    )
    assert Path(location.strip()).resolve() == ENGINE.resolve()
    import resource
    # Two verifier workers plus the parent share the budget. A per-process
    # ceiling limits private address space even when a batch is malformed.
    limit=900*1024*1024
    resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
    folder = out / "official"
    folder.mkdir(exist_ok=True)
    records = []
    for i, salt in enumerate(f"pebble-{width}-{digest[:16]}-20261226-{letter}" for letter in "ABC"):
        if "--only" in sys.argv and i != int(sys.argv[sys.argv.index("--only") + 1]):
            continue
        cmd = [
            exe,
            "-B",
            str(VERIFY),
            str(f),
            "--n-p",
            "10",
            "--shots-per-x",
            "64",
            "--max-workers",
            str(len(cpus)),
            "--batch-size",
            "5376",
            "--salt",
            salt,
        ]
        p = folder / f"verify_{i}.json"
        receipt = folder / f"command_{i}.json"
        if not p.exists():
            started = time.monotonic()
            meta = dict(
                salt=salt,
                cmd=cmd,
                started=datetime.now(timezone.utc).isoformat(),
                cpus=cpus,
                engine_sha256=ENGINE_SHA,
                verifier_sha256=VERIFY_SHA,
                circuit_sha256=digest,
            )
            put(receipt, meta)
            print("Starting", salt, meta["started"], digest, flush=True)
            r = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True)
            meta.update(returncode=r.returncode, elapsed=time.monotonic() - started)
            put(receipt, meta)
            (folder / f"verify_{i}.stderr").write_text(r.stderr)
            if r.returncode:
                (folder / f"verify_{i}.error").write_text(r.stdout)
                raise RuntimeError((r.returncode, r.stdout[-1800:], r.stderr[-1800:]))
            rec = json.loads(r.stdout)
            p.write_text(r.stdout)
        meta = get(receipt)
        rec = get(p)
        assert (
            meta["salt"] == salt and rec["verified_shots"] == 200540928 and rec["status"] == "PASS"
        )
        assert rec["circuit_sha256"] == sha(f) == digest and rec["num_qubits"] == width
        assert sha(ENGINE) == ENGINE_SHA and sha(VERIFY) == VERIFY_SHA
        records.append(dict(salt=salt, **rec))
        maximum = max(r["score"] for r in records)
        summary = dict(
            complete=len(records) == 3,
            circuit_sha256=digest,
            score_mean=statistics.mean(r["score"] for r in records),
            score_max=maximum,
            mean_toffoli=statistics.mean(r["toffoli_count"] for r in records),
            total_shots=sum(r["verified_shots"] for r in records),
            beats_58597=len(records) == 3 and maximum < 58597,
            beats_53000=len(records) == 3 and maximum < 53000,
            results=records,
        )
        if "--only" not in sys.argv:
            put(folder / "summary.json", summary)
        print("PASS", salt, rec["score"], meta["elapsed"], flush=True)


if __name__ == "__main__":
    main()
