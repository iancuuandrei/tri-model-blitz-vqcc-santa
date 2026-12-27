"""Fill the README placeholders from certify.json and the summaries (run after tools/certify.py)."""
import io
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
c = json.load(open(os.path.join(ROOT, "certify.json")))
score = c["score_replay"]


def run(args):
    return subprocess.run([sys.executable, "-I"] + args, capture_output=True, text=True, cwd=ROOT).stdout


summ = run([os.path.join(ROOT, "tools", "summary.py"), "size"])
parts = summ.strip().split("\n\n")
sources = parts[0] if parts else ""
engines = parts[1].split("| Seed length")[0].strip() if len(parts) > 1 else ""
sizes = "| Seed length" + summ.split("| Seed length", 1)[1].strip() if "| Seed length" in summ else ""
rs = run([os.path.join(ROOT, "tools", "remat_stats.py")]).strip().split("\n")
remat_head = rs[0] if rs else ""
n_prog = remat_head.split(":")[1].split(",")[0].strip() if ":" in remat_head else "?"
n_rec = remat_head.split(":")[-1].strip() if ":" in remat_head else "?"
# remat successes from engine logs
succ = 0
jobs = 0
for d in os.listdir(os.path.join(ROOT, "runs")):
    rd = os.path.join(ROOT, "runs", d)
    if not os.path.isdir(rd):
        continue
    for fn in os.listdir(rd):
        if fn.endswith(".log") and not fn.endswith(".c"):
            for line in open(os.path.join(rd, fn), errors="replace"):
                if " remat " in line and " -> " in line:
                    jobs += 1
                    try:
                        k = line.split(" remat ")[1].split("/")[0]
                        if int(k) > 0:
                            succ += 1
                    except (ValueError, IndexError):
                        pass
remat = (f"{n_prog} final programs compute some value more than once ({n_rec} recomputed instructions in total); in each "
         f"of them the rematerialising scheduler turned a value set that does not fit 48 registers into a program shorter "
         f"than the incumbent. Across all cooling jobs, {succ} of {jobs} jobs logged at least one improvement that needed "
         f"recomputed values.")
sim = c.get("value_set_similarity", {})
vlog = c["verifier"].strip()
rep = {
    "{{SCORE}}": f"{score:,}", "{{SAVED}}": f"{c['saved_vs_seed']:,}", "{{IMPROVED}}": f"{c['rows_improved_vs_seed']:,}",
    "{{NEED132}}": f"{score - 131999:,}", "{{NEED126}}": f"{score - 125999:,}", "{{NEED123}}": f"{score - 123787:,}",
    "{{VERIFY}}": vlog, "{{BEATZ}}": str(c["strictly_beat_zikuanqi"]), "{{BEATB}}": str(c["strictly_beat_best_public"]),
    "{{TIEZ}}": str(c["tie_zikuanqi"]), "{{SOURCES}}": sources, "{{ENGINES}}": engines, "{{SIZES}}": sizes,
    "{{REMAT}}": remat, "{{JMEAN}}": f"{sim.get('mean_all', 0):.3f}", "{{JBIG}}": f"{sim.get('mean_len_ge_100', 0):.3f}",
}
p = os.path.join(ROOT, "README.md")
s = open(p, encoding="utf-8").read()
for k, v in rep.items():
    s = s.replace(k, v)
open(p, "w", encoding="utf-8").write(s)
left = [k for k in rep if k in s]
print("filled; leftover placeholders:", left)
