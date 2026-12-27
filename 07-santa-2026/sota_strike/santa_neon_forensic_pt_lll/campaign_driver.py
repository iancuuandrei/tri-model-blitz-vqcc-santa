import argparse
import csv
import json
import os
import subprocess
import sys

OFFICIAL_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
FRONTIER_SUB = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\submission.csv"
ASTRA_SUB = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_astra_gpu_sniper\submission_gpu_sniper.csv"
STARTS_CSV = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\zikuanqi-santa\vendor\slow_cooling\starts.csv"
ELF_CALC_EXE = r"D:\tri-model-blitz\03-santa-2026-elf-calc\target\release\elf-calc.exe"
WORK_DIR = r"D:\tri-model-blitz\03-santa-2026-elf-calc\sota_strike\santa_neon_forensic_pt_lll"
PROFILE_JSON = os.path.join(WORK_DIR, "official_profile.json")
IMPROVEMENTS_JSON = os.path.join(WORK_DIR, "best_improvements.json")
OUT_SUBMISSION = os.path.join(WORK_DIR, "submission_forensic_pt.csv")

def load_puzzles():
    out = {}
    with open(OFFICIAL_PUZZLES, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["id"]] = {
                "starts": json.loads(r["starting_values"]),
                "targets": json.loads(r["targets"]),
                "vlim": int(r["value_limit"]),
                "regs": int(r["registers"]),
            }
    return out

def load_base_submission():
    out = {}
    order = []
    with open(FRONTIER_SUB, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            order.append(r["id"])
            out[r["id"]] = json.loads(r["program"])
    # Also merge verified Astra 123,779 baseline (per-puzzle min) if present
    if os.path.exists(ASTRA_SUB):
        with open(ASTRA_SUB, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                pid = r["id"]
                p = json.loads(r["program"])
                if pid in out and len(p) < len(out[pid]):
                    out[pid] = p
    return order, out

def load_improvements():
    if os.path.exists(IMPROVEMENTS_JSON):
        with open(IMPROVEMENTS_JSON, encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_improvements(imp):
    with open(IMPROVEMENTS_JSON, "w", encoding="utf-8") as f:
        json.dump(imp, f)

def verify_program_py(puz, prog):
    if len(prog) > 4096:
        return False, "too long"
    regs = [None] * puz["regs"]
    for i, v in enumerate(puz["starts"]):
        regs[i] = v
    need = set(puz["targets"]) - set(puz["starts"])
    vlim = puz["vlim"]
    for op, a, b, d in prog:
        if not (0 <= a < 48 and 0 <= b < 48 and 0 <= d < 48):
            return False, "bad reg"
        x, y = regs[a], regs[b]
        if x is None or y is None:
            return False, "undef reg"
        if op == "+":
            v = x + y
        elif op == "-":
            if x <= y:
                return False, "neg sub"
            v = x - y
        elif op == "*":
            v = x * y
        elif op == "/":
            if y == 0 or x % y != 0:
                return False, "bad div"
            v = x // y
        else:
            return False, "bad op"
        if v <= 0 or v > vlim:
            return False, "range"
        regs[d] = v
        need.discard(v)
    if need:
        return False, f"missing {len(need)}"
    return True, "ok"

def select_puzzles(wave_mode, count, seed_offset=0):
    with open(PROFILE_JSON, encoding="utf-8") as f:
        prof = json.load(f)
    pbyid = {r["id"]: r for r in prof}
    # Load starts.csv ids
    starts_ids = set()
    with open(STARTS_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            starts_ids.add(r["id"])

    # Compute family-normalized anomaly score (how inefficient is this puzzle compared to peers of same fam & log_max?)
    # Plus extra weight for large excess, non-blocked or borderline register peak, or missing LCM/ACD hubs!
    if wave_mode == "diverse_test":
        # 12 puzzles across all 4 families: worst bits/op & highest excess
        picks = []
        for fam in ["independent", "mixed", "shared", "multiplicative"]:
            cands = [r for r in prof if r["fam"] == fam and r["lb"] >= 20]
            cands.sort(key=lambda r: (r["bits_per_op"], -r["excess"]))
            picks.extend([r["id"] for r in cands[:3]])
        return picks[:count]
    elif wave_mode == "high_yield":
        # Score every puzzle by expected ops saved per minute:
        # 1) Programs with len in [85, 220] & worst bits/op within their family/bit-tier!
        # 2) Bonus for high excess, moderate peak (<48), or alt start in starts.csv
        scored = []
        # Group by (fam, bit_bin)
        groups = {}
        for r in prof:
            if r["fam"] == "tiny" or r["len"] < 40:
                continue
            key = (r["fam"], round(r["log_max"] / 8))
            groups.setdefault(key, []).append(r["bits_per_op"])
        med_bpo = {k: sorted(v)[len(v)//2] for k, v in groups.items()}
        for r in prof:
            if r["fam"] == "tiny" or r["len"] < 45:
                continue
            key = (r["fam"], round(r["log_max"] / 8))
            bpo_deficit = med_bpo[key] - r["bits_per_op"] # positive = WORSE than peers!
            # Expected ops over peer median:
            est_slack = max(0.0, bpo_deficit) * (r["len"] / max(r["bits_per_op"], 1.0))
            sc = est_slack * 3.0 + 0.06 * r["excess"]
            if r["id"] in starts_ids:
                sc += 4.0
            if r["peak_live_vals"] >= 48:
                sc += 1.5 # 48-reg wall puzzles were under-searched by public triwalk!
            if r["fam"] == "independent" and r["len"] >= 140:
                sc += 3.0
            if r["fam"] == "mixed" and r["len"] >= 110:
                sc += 2.5
            scored.append((sc, r["id"]))
        scored.sort(reverse=True)
        return [pid for _, pid in scored[seed_offset:seed_offset + count]]
    elif wave_mode == "wall48":
        # Specifically attack the 48-register wall puzzles (independent & mixed, len 170-264)!
        cands = [r for r in prof if r["peak_live_vals"] >= 48]
        cands.sort(key=lambda r: (-r["len"], r["bits_per_op"]))
        return [r["id"] for r in cands[seed_offset:seed_offset + count]]
    elif wave_mode == "mid_fast":
        # Medium-length puzzles (60-150 ops) where PT moves ultra-fast (millions of steps/min!)
        cands = [r for r in prof if 55 <= r["len"] <= 155 and r["fam"] != "tiny"]
        groups = {}
        for r in cands:
            key = (r["fam"], round(r["log_max"] / 8))
            groups.setdefault(key, []).append(r["bits_per_op"])
        med_bpo = {k: sorted(v)[len(v)//2] for k, v in groups.items()}
        cands.sort(key=lambda r: (r["bits_per_op"] - med_bpo[(r["fam"], round(r["log_max"] / 8))], -r["excess"]))
        return [r["id"] for r in cands[seed_offset:seed_offset + count]]
    elif wave_mode == "alt_starts":
        # Puzzles with alternative lineages in starts.csv!
        cands = [pbyid[pid] for pid in starts_ids if pid in pbyid]
        cands.sort(key=lambda r: (-r["excess"], r["bits_per_op"]))
        return [r["id"] for r in cands[seed_offset:seed_offset + count]]
    else:
        raise ValueError(wave_mode)

def write_jobs_file(job_path, pids, base_sub, imp, secs, seed_base):
    with open(job_path, "w", encoding="utf-8") as f:
        for idx, pid in enumerate(pids):
            prog = imp.get(pid, base_sub[pid])
            f.write(f"J {pid} {secs:.1f} {seed_base + idx * 17} {len(prog)}\n")
            for op, a, b, d in prog:
                f.write(f"{op} {a} {b} {d}\n")

def ingest_results(out_path, puzs, base_sub, imp):
    if not os.path.exists(out_path):
        return 0, 0
    new_wins = 0
    new_saved = 0
    with open(out_path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]
    i = 0
    while i < len(lines):
        if not lines[i].startswith("R "):
            i += 1
            continue
        parts = lines[i].split()
        pid = parts[1]
        best_len = int(parts[3])
        prog = []
        for k in range(1, best_len + 1):
            op, a, b, d = lines[i + k].split()
            prog.append([op, int(a), int(b), int(d)])
        i += best_len + 1
        cur_best = imp.get(pid, base_sub[pid])
        if len(prog) < len(cur_best):
            ok, msg = verify_program_py(puzs[pid], prog)
            if ok:
                saved = len(cur_best) - len(prog)
                imp[pid] = prog
                new_wins += 1
                new_saved += saved
                print(f"  [ACCEPTED] {pid}: {len(cur_best)} -> {len(prog)} (-{saved})")
            else:
                print(f"  [REJECTED] {pid}: {msg}")
    return new_wins, new_saved

def build_and_verify_submission(order, base_sub, imp):
    tot = 0
    tot_base = 0
    n_imp = 0
    with open(OUT_SUBMISSION, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "program"])
        for pid in order:
            bp = base_sub[pid]
            p = imp.get(pid, bp)
            if len(p) < len(bp):
                n_imp += 1
            tot += len(p)
            tot_base += len(bp)
            w.writerow([pid, json.dumps(p, separators=(",", ":"))])
    print(f"Wrote {OUT_SUBMISSION}: score={tot} (baseline={tot_base}, saved={tot_base - tot}, improved_puzzles={n_imp})")
    res = subprocess.run([ELF_CALC_EXE, "verify", "--input", OFFICIAL_PUZZLES, "--submission", OUT_SUBMISSION],
                         capture_output=True, text=True)
    print("elf-calc.exe verify output:")
    print(res.stdout.strip())
    if res.stderr.strip():
        print("STDERR:", res.stderr.strip())
    if res.returncode != 0:
        raise RuntimeError(f"elf-calc.exe verify FAILED with rc={res.returncode}")
    return tot

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", default="diverse_test")
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--secs", type=float, default=30.0)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--replicas", type=int, default=10)
    ap.add_argument("--slo", type=float, default=0.008)
    ap.add_argument("--shi", type=float, default=1.6)
    ap.add_argument("--slice", type=float, default=0.06)
    ap.add_argument("--rb", type=float, default=0.45)
    ap.add_argument("--repair", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tag", default="w1")
    ap.add_argument("--ids", default="")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    puzs = load_puzzles()
    order, base_sub = load_base_submission()
    imp = load_improvements()

    if args.verify_only:
        build_and_verify_submission(order, base_sub, imp)
        return

    if args.ids:
        pids = [x.strip() for x in args.ids.split(",") if x.strip()]
    else:
        pids = select_puzzles(args.wave, args.count, args.offset)
    print(f"Wave {args.tag} ({args.wave}): {len(pids)} puzzles, {args.secs}s each, threads={min(3, args.threads)}")
    print("  IDs:", pids)

    job_win = os.path.join(WORK_DIR, f"jobs_{args.tag}.txt")
    out_win = os.path.join(WORK_DIR, f"out_{args.tag}.txt")
    if os.path.exists(out_win):
        os.remove(out_win)
    write_jobs_file(job_win, pids, base_sub, imp, args.secs, args.seed)

    def to_wsl(p):
        p = p.replace("\\", "/")
        return "/mnt/" + p[0].lower() + p[2:]

    cmd = [
        "wsl", "-e", "bash", "-c",
        f"{to_wsl(os.path.join(WORK_DIR, 'bin', 'pt_lll_engine'))} "
        f"--jobs {to_wsl(job_win)} "
        f"--puzzles {to_wsl(OFFICIAL_PUZZLES)} "
        f"--starts {to_wsl(STARTS_CSV)} "
        f"--out {to_wsl(out_win)} "
        f"--secs {args.secs} "
        f"--threads {min(3, args.threads)} "
        f"--replicas {args.replicas} "
        f"--slo {args.slo} --shi {args.shi} --slice {args.slice} --rb {args.rb} --repair {args.repair}"
    ]
    subprocess.run(cmd, check=True)

    nw, ns = ingest_results(out_win, puzs, base_sub, imp)
    save_improvements(imp)
    print(f"Wave {args.tag} ingested: +{nw} improved puzzles, -{ns} ops saved!")
    build_and_verify_submission(order, base_sub, imp)

if __name__ == "__main__":
    main()
