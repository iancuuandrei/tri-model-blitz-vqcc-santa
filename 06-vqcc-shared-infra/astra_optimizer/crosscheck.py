"""Round-trip both native encodings via a separately built upstream simulator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np
from invsqrt import Plan, Spec, ticks

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=64)
    parser.add_argument("--winner-only", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    os.chdir(ROOT)
    data = json.loads((ROOT/"results_astra.json").read_text())
    wsl = ["wsl.exe", "--"] if os.name == "nt" else []
    scratch = ROOT/".temp"
    scratch.mkdir(exist_ok=True)
    env = dict(os.environ, TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch))
    if not (scratch/"qualtran_replay").exists():
        subprocess.run(wsl+["bash", "build_qualtran.sh"], check=True, env=env)
    revision = subprocess.check_output(["git", "-C", "../third_party/Qualtran",
                                        "rev-parse", "HEAD"], text=True).strip()
    receipts = []
    for exp in data["experiments"]:
        s = Spec(**exp["spec"])
        x = (np.arange(1, s.maximum+1, dtype=np.uint64) if exp["coverage"] == "exhaustive"
             else np.load(ROOT/f"gates/np{s.n_p}/inputs.npy"))
        variants = sorted(exp["variants"], key=lambda r:r["C_fusion"])
        for i, row in enumerate(variants):
            if args.winner_only and i:
                continue
            stem = row["artifact_stem"]
            sha = hashlib.sha256(Path(stem+".kmb").read_bytes()).hexdigest()
            if sha != row["kmb_sha256"]:
                raise RuntimeError("artifact hash mismatch")
            count = args.repeats if i==0 and s.n_p==10 else 1
            plan = Plan(**row["plan"])

            def batch(job):
                group, values = job
                pairfile = f".temp/{row['name']}-{group}.pairs"
                with open(pairfile, "wb") as fd:
                    for start in range(0, len(values), 131072):
                        chunk = values[start:start+131072]
                        y = ticks(s, plan, chunk)
                        np.column_stack((chunk,y)).astype("<u8").tofile(fd)
                line = subprocess.check_output(wsl+[".temp/qualtran_replay", stem, pairfile, str(count)],
                                               env=env, text=True).strip()
                if f"PASS inputs={len(values)} repeats={count}" not in line:
                    raise RuntimeError(line)
                Path(pairfile).unlink()
                return line

            groups = args.workers if len(x) > 500000 else 1
            with ThreadPoolExecutor(max_workers=groups) as pool:
                lines = list(pool.map(batch, enumerate(np.array_split(x, groups))))
            print(stem, "PASS", len(x), "inputs x", count, "shots", flush=True)
            receipts.append(dict(stem=stem, kmb_sha256=sha, qualtran=revision,
                                 inputs=len(x), repeats=count, seed_per_batch=20261225,
                                 batches=lines))
            name = "winner_check.json" if args.winner_only else "qualtran_checks.json"
            Path(name).write_text(json.dumps(receipts, indent=2)+"\n")


if __name__ == "__main__":
    main()
