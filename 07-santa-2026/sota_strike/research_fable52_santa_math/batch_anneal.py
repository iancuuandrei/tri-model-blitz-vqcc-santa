"""Run SAEP from the reference on a list of puzzles, N parallel workers; write results JSON + best programs."""
import sys, os, json, time
from concurrent.futures import ThreadPoolExecutor
from elflib import *
from run_anneal import anneal
PZ = load_puzzles(); SUB = load_sub()
ids = sys.argv[1].split(","); workers = int(sys.argv[2]); out = sys.argv[3]
kw = dict(a.split("=") for a in sys.argv[4:])
from_ref = kw.pop("ref", "1") == "1"
def job(pid):
    prog, info = anneal(pid, PZ, SUB, from_ref=from_ref, tag="_b", **kw)
    res = dict(id=pid, ref=len(SUB[pid]), new=info.get("len"), sec=info.get("sec"), stdout=info.get("stdout"), err=info.get("err"))
    if prog and info["len"] < len(SUB[pid]):
        json.dump(prog, open(os.path.join("work", f"WIN_{pid}_{info['len']}.json"), "w"))
    print(res, flush=True)
    return res
with ThreadPoolExecutor(workers) as ex:
    R = list(ex.map(job, ids))
json.dump(R, open(out, "w"), indent=1)
print("TOTAL ref", sum(r["ref"] for r in R), "new", sum((r["new"] or r["ref"]) for r in R), "wins", sum(1 for r in R if r["new"] and r["new"] < r["ref"]))
