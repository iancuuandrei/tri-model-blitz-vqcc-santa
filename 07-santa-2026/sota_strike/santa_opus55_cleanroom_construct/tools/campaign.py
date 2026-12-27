"""Back-to-back epochs (unattended). Each epoch = tools/epoch.py run; a STOP file in runs/ ends the loop.
usage: python -I tools/campaign.py --name c1 --workers 2 --plan plan.json
plan.json: list of epoch arg dicts, cycled with fresh seeds until STOP or --hours elapse."""
import argparse, json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--plan", required=True)
ap.add_argument("--hours", type=float, default=6.0)
ap.add_argument("--seed0", type=int, default=100)
a = ap.parse_args()
plan = json.load(open(a.plan))
stop = os.path.join(ROOT, "runs", "STOP_" + a.name)
t0 = time.time(); k = 0
while time.time() - t0 < a.hours * 3600 and not os.path.exists(stop):
    e = dict(plan[k % len(plan)]); k += 1
    tag = f"{a.name}_{k:03d}"
    cmd = [sys.executable, "-I", os.path.join(ROOT, "tools", "epoch.py"), "--tag", tag, "--workers", str(a.workers), "--seed", str(a.seed0 + k)]
    for key, v in e.items():
        cmd += ["--" + key.replace("_", "-"), str(v)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    with open(os.path.join(ROOT, "logs", f"campaign_{a.name}.log"), "a") as f:
        f.write(time.strftime("%H:%M:%S ") + " ".join(cmd[3:]) + "\n" + r.stdout[-2000:] + r.stderr[-2000:] + "\n")
