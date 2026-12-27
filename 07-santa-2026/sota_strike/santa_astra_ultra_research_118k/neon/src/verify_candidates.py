import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter, defaultdict

ROOT = r"D:\tri-model-blitz\03-santa-2026-elf-calc"
PARENT = os.path.join(ROOT, "sota_strike", "santa_astra_ultra_research_118k")
NEON = os.path.join(PARENT, "neon")

PUZZLES_CSV = os.path.join(ROOT, "data", "official", "puzzles.csv")
FRONTIER_CSV = os.path.join(ROOT, "sota_strike", "santa_astra73_shared_dag_sub122k", "submission_best_frontier.csv")
VERIFIER_EXE = os.path.join(ROOT, "target", "release", "elf-calc.exe")
COHORT_TXT = os.path.join(PARENT, "cohort.txt")


def load_puzzles():
    out = {}
    with open(PUZZLES_CSV, "r", newline="") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = {
                "starts": json.loads(r["starting_values"]),
                "targets": json.loads(r["targets"]),
                "limit": int(r["value_limit"]),
                "K": int(r["registers"]),
            }
    return out


def compute_borrowing_and_anatomy(puz, prog):
    K = puz["K"]
    regs = [None] * K
    rn = [None] * K
    ts = set(puz["targets"])
    nodes = []
    for i, v in enumerate(puz["starts"]):
        regs[i] = v
        rn[i] = i
        nodes.append({"idx": i, "val": v, "op": "START", "p1": -1, "p2": -1, "step": -1, "is_target": v in ts})
    for st, (op, r1, r2, rd) in enumerate(prog):
        a, b = regs[r1], regs[r2]
        p1, p2 = rn[r1], rn[r2]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        idx = len(nodes)
        nodes.append({"idx": idx, "val": v, "op": op, "p1": p1, "p2": p2, "step": st, "is_target": v in ts})
        regs[rd] = v
        rn[rd] = idx

    consumers = defaultdict(list)
    for nd in nodes:
        if nd["op"] != "START":
            consumers[nd["p1"]].append(nd["idx"])
            if nd["p2"] != nd["p1"]:
                consumers[nd["p2"]].append(nd["idx"])

    first_t = {}
    for nd in nodes:
        if nd["is_target"] and nd["val"] not in first_t:
            first_t[nd["val"]] = nd["idx"]

    private_nodes = set()
    boundary_reads = Counter()
    for tv, tidx in first_t.items():
        if nodes[tidx]["op"] == "START":
            continue
        stack = [tidx]
        vis = set()
        seen_b = set()
        while stack:
            u = stack.pop()
            if u in vis:
                continue
            vis.add(u)
            private_nodes.add(u)
            nd = nodes[u]
            for p in (nd["p1"], nd["p2"]):
                if p >= 0:
                    pnd = nodes[p]
                    if pnd["op"] != "START" and not pnd["is_target"] and len(consumers[p]) == 1:
                        stack.append(p)
                    elif pnd["op"] != "START":
                        seen_b.add(p)
        for b in seen_b:
            boundary_reads[b] += 1

    R = len(boundary_reads)
    reads = sum(boundary_reads.values())
    ops = Counter(ins[0] for ins in prog)
    return {
        "len": len(prog),
        "private": len(private_nodes),
        "shared": len(prog) - len(private_nodes),
        "R": R,
        "reads": reads,
        "readers_per_R": round(reads / max(1, R), 4),
        "ops": dict(ops),
    }


def verify_method_csv(method_name, progs_by_id, base_rows, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    # Never name submission_improved.csv!
    csv_path = os.path.join(out_dir, f"cand_{method_name}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid, orig_prog_str in base_rows:
            if pid in progs_by_id:
                w.writerow([pid, json.dumps(progs_by_id[pid], separators=(",", ":"))])
            else:
                w.writerow([pid, orig_prog_str])
    env = os.environ.copy()
    env["TEMP"] = os.path.join(NEON, "tmp")
    env["TMP"] = os.path.join(NEON, "tmp")
    env["TMPDIR"] = os.path.join(NEON, "tmp")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["RAYON_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [VERIFIER_EXE, "verify", "--input", PUZZLES_CSV, "--submission", csv_path],
        capture_output=True,
        text=True,
        env=env,
        cwd=NEON,
    )
    h = hashlib.sha256()
    with open(csv_path, "rb") as bf:
        for chunk in iter(lambda: bf.read(65536), b""):
            h.update(chunk)
    return {
        "csv_path": csv_path,
        "sha256": h.hexdigest(),
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def main():
    jsonl_path = sys.argv[1]
    out_json = sys.argv[2] if len(sys.argv) > 2 else os.path.join(NEON, "verified_summary.json")
    cand_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(NEON, "candidates")

    puzzles = load_puzzles()
    base_rows = []
    frontier_lens = {}
    with open(FRONTIER_CSV, "r", newline="") as f:
        for r in csv.DictReader(f):
            base_rows.append((r["id"], r["program"]))
            frontier_lens[r["id"]] = len(json.loads(r["program"]))

    by_method = defaultdict(dict)
    meta_by_method = defaultdict(dict)
    with open(jsonl_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            m = rec["method"]
            pid = rec["id"]
            meta_by_method[m][pid] = {
                "seed": rec.get("seed"),
                "cpu_sec": rec.get("cpu_sec"),
                "ok": rec["ok"],
                "len": rec["len"],
                "peak_live": rec["peak_live"],
                "remat": rec["remat"],
                "err": rec["err"],
                "votes": rec.get("votes"),
                "multi_votes": rec.get("multi_votes"),
                "partial_splits": rec.get("partial_splits"),
                "diff_edges": rec.get("diff_edges"),
                "mean_t_per_vote": rec.get("mean_t_per_vote"),
                "frontier_len": frontier_lens[pid],
                "delta_vs_frontier": (rec["len"] - frontier_lens[pid]) if rec["ok"] else None,
            }
            if rec["ok"]:
                by_method[m][pid] = rec["prog"]
                meta_by_method[m][pid]["anatomy"] = compute_borrowing_and_anatomy(puzzles[pid], rec["prog"])

    report = {}
    for m, progs in sorted(by_method.items()):
        ver = verify_method_csv(m, progs, base_rows, cand_dir)
        solved = len(progs)
        tot_len = sum(len(p) for p in progs.values())
        ref_len = sum(frontier_lens[pid] for pid in progs)
        tot_cpu = round(sum((meta_by_method[m][pid].get("cpu_sec") or 0.0) for pid in meta_by_method[m]), 4)
        tot_remat = sum((meta_by_method[m][pid].get("remat") or 0) for pid in progs)
        max_pk = max((meta_by_method[m][pid].get("peak_live") or 0) for pid in progs) if progs else 0
        # Pooled readers/R across solved puzzles
        tot_R = sum(meta_by_method[m][pid]["anatomy"]["R"] for pid in progs)
        tot_reads = sum(meta_by_method[m][pid]["anatomy"]["reads"] for pid in progs)
        tot_priv = sum(meta_by_method[m][pid]["anatomy"]["private"] for pid in progs)
        tot_shared = sum(meta_by_method[m][pid]["anatomy"]["shared"] for pid in progs)
        report[m] = {
            "solved_count": solved,
            "total_len_on_solved": tot_len,
            "frontier_len_on_solved": ref_len,
            "delta_vs_frontier": tot_len - ref_len,
            "total_cpu_sec": tot_cpu,
            "total_remat_ops": tot_remat,
            "max_peak_live": max_pk,
            "pooled_private": tot_priv,
            "pooled_shared": tot_shared,
            "pooled_R": tot_R,
            "pooled_reads": tot_reads,
            "pooled_readers_per_R": round(tot_reads / max(1, tot_R), 4),
            "verifier": ver,
            "per_puzzle": meta_by_method[m],
        }
        status = "VERIFIED" if ver["returncode"] == 0 else "FAILED"
        print(
            f"{m:<24} solved={solved:2d} tot={tot_len:5d} (ref={ref_len:4d}, d={tot_len-ref_len:+5d}) "
            f"rd/R={report[m]['pooled_readers_per_R']:.3f} pk={max_pk:2d} rm={tot_remat:3d} cpu={tot_cpu:6.2f}s [{status}]"
        )
        if ver["returncode"] != 0:
            print("  STDERR:", ver["stderr"])

    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()
