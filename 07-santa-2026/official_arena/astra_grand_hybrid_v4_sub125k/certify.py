"""Independent exact-integer VM and score ledger. Use from this directory."""

import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PUZZLES = ROOT / "data/official/puzzles.csv"
VERIFY = ROOT / "target/release/elf-calc.exe"
OUT = HERE / "submission_grand_hybrid_v4.csv"
WARM = "sub_official_superfusion_v6.csv"
EXPECTED = {
    WARM: 144701,
    "submission_theorem_b_rust.csv": 145560,
    "submission_official_1000_v7_144702.csv": 144702,
    "submission_neon_bank_mitm.csv": 144709,
    "submission_moonshot_lattice_div.csv": 180100,
    "submission_championship_v3.csv": 149623,
}


def check(ok, *info):
    if not ok:
        raise ValueError(info)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def rows(file, header):
    with file.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        check(r.fieldnames == header, file, "bad header")
        seen = set()
        for row in r:
            k = row["id"]
            check(
                k and k not in seen and None not in row and None not in row.values(),
                file,
                k,
            )
            seen.add(k)
            yield k, row


def infer(s, t):
    if len(t) <= 5 and max(t).bit_length() <= 10:
        return "tiny"
    if max(s) > 40 and min(t) * 10 >= max(t):
        return "indep"
    dec, count = Counter(len(str(x)) for x in sorted(t)).most_common(1)[0]
    if len(t) >= 20 and dec >= 11 and count >= 12:
        return "mixed"
    return "dag_big" if max(t).bit_length() >= 45 else "dag_med"


def read_puzzles():
    p = {}
    for k, r in rows(
        PUZZLES, ["id", "starting_values", "targets", "value_limit", "registers"]
    ):
        s, t = json.loads(r["starting_values"]), json.loads(r["targets"])
        limit, n = int(r["value_limit"]), int(r["registers"])
        check(n == 48 and 0 < len(s) <= n and t and len(t) == len(set(t)), k)
        check(all(type(x) is int and 1 <= x <= limit for x in s + t), k)
        p[k] = (s, t, limit, n, infer(s, t))
    check(len(p) == 1000 and sum(len(r[1]) for r in p.values()) == 26902, "input shape")
    check(
        digest(PUZZLES)
        == "b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428",
        "wrong puzzles",
    )
    return p


def replay(file, p):
    lens, ops, stat = {}, {}, Counter()
    for k, r in rows(file, ["id", "program"]):
        s, t, limit, n, _ = p[k]
        env = s.copy() + [None] * (n - len(s))
        need = set(t) - set(s)
        raw = r["program"]
        size = len(raw.encode("utf-8"))
        check(size <= 128 * 1024, file, k, "bytes", size)
        code = json.loads(raw)
        check(type(code) is list and len(code) <= 4096, file, k, "program")
        lens[k] = len(code)
        stat["max_program_bytes"] = max(stat["max_program_bytes"], size)
        stat["max_ops"] = max(stat["max_ops"], len(code))
        for pc, ins in enumerate(code):
            check(type(ins) is list and len(ins) == 4, file, k, pc, "instruction")
            op, i, j, h = ins
            check(
                all(type(q) is int and 0 <= q < n for q in (i, j, h)),
                file,
                k,
                pc,
                "register",
            )
            stat["max_register_index"] = max(stat["max_register_index"], i, j, h)
            a, b = env[i], env[j]
            check(a is not None and b is not None, file, k, pc, "uninitialized")
            if op == "+":
                c = a + b
            elif op == "-":
                check(a > b, file, k, pc, "subtraction")
                c = a - b
            elif op == "*":
                c = a * b
            elif op == "/":
                check(b > 0 and a % b == 0, file, k, pc, "division")
                c = a // b
            else:
                raise ValueError((file, k, pc, "unknown opcode", op))
            check(1 <= c <= limit, file, k, pc, "value", c, limit)
            ops[op] = ops.get(op, 0) + 1
            env[h] = c
            need.discard(c)
        check(not need, file, k, "missing", need)
    check(lens.keys() == p.keys(), file, "id set")
    return lens, {
        **stat,
        "operations": ops,
        "puzzles": len(lens),
        "score": sum(lens.values()),
        "coverage": "initial and every write",
    }


def verify(file, score):
    proc = subprocess.run(
        [str(VERIFY), "verify", "--input", str(PUZZLES), "--submission", str(file)],
        capture_output=True,
        encoding="utf-8",
        cwd=HERE,
    )
    out = proc.stdout + proc.stderr + f"VERIFY_EXIT_CODE={proc.returncode}\n"
    (HERE / "verify_v4.log").write_text(out, encoding="utf-8")
    print(out, end="")
    check(
        proc.returncode == 0
        and f"VERIFIED puzzles=1000 score={score} " in out
        and digest(file) in out
        and digest(PUZZLES) in out,
        "official verification failed",
    )
    return proc.returncode


def main():
    csv.field_size_limit(1024 * 1024)
    check(
        len(sys.argv) == 2 and re.fullmatch(r"[a-z0-9_]+", sys.argv[1]),
        "supply final checkpoint name",
    )
    stage_args = {
        x.split()[0]: x.split()[1:]
        for x in (HERE / "stages.txt").read_text().splitlines()
        if x.strip() and not x.startswith("#")
    }
    stage_list = list(stage_args)
    p = read_puzzles()
    files, orig = {}, {}
    for name, total in EXPECTED.items():
        file = HERE / "inputs" / name
        counts, run = replay(file, p)
        check(run["score"] == total, file, "donor score")
        orig[name] = counts
        files[name] = {"sha256": digest(file), "operations": total}
    warm = orig[WARM]
    fused = {k: min(v[k] for v in orig.values()) for k in p}
    old = fused.copy()
    check(sum(old.values()) == 144523, "fusion")
    stages = []
    groups = {}
    for name in stage_list:
        path = HERE / (name + ".tsv")
        ids = set()
        with path.open(newline="") as f:
            table = list(csv.DictReader(f, delimiter="\t"))
        saved = 0
        wins = 0
        for row in table:
            k = row["id"]
            before = old[k]
            after = int(row["out"])
            check(
                k not in ids
                and int(row["warm"]) == warm[k]
                and int(row["in"]) == before
                and after <= before,
                name,
                k,
                "stage mismatch",
            )
            check(row["family"] == p[k][-1], name, k, "family mismatch")
            old[k] = after
            saved += before - after
            wins += after < before
            ids.add(k)
        checkpoint = HERE / (name + ".csv")
        lengths = {
            i: len(json.loads(r["program"]))
            for i, r in rows(checkpoint, ["id", "program"])
        }
        check(lengths == old, name, "CSV differs from ledger")
        stages.append(
            {
                "name": name,
                "mode": stage_args[name][0],
                "rounds": int(stage_args[name][1]),
                "width": int(stage_args[name][2]),
                "seed": int(stage_args[name][3]),
                "flags": stage_args[name][4:],
                "jobs": len(ids),
                "score": sum(old.values()),
                "saved": saved,
                "wins": wins,
                "sha256": digest(checkpoint),
                "stats": {
                    q: sum(int(r.get(q, 0)) for r in table)
                    for q in (
                        "covered",
                        "shifts",
                        "hits",
                        "cuts",
                        "bank_before",
                        "bank_after",
                        "bucket_hits",
                        "gauss_hits",
                    )
                },
            }
        )
        if name in {
            "joint",
            "wide1",
            "wide2",
            "wide3",
            "pressure",
            "pressure2",
            "pressure3",
            "integrated",
        }:
            groups[name] = ids
        if name == sys.argv[1]:
            break
    check(stages[-1]["name"] == sys.argv[1], "unknown checkpoint")
    chosen = HERE / (sys.argv[1] + ".csv")
    new, vm = replay(chosen, p)
    check(
        old == new and all(new[k] <= warm[k] for k in new),
        "regression or inconsistency",
    )
    if OUT.exists():
        prev, _ = replay(OUT, p)
        check(all(new[k] <= prev[k] for k in new), "published regression")
    if all(k in groups for k in ("wide1", "wide2", "wide3")):
        check(
            len(groups["wide1"]) == 300
            and (groups["wide1"] | groups["wide2"] | groups["wide3"])
            == {k for k, v in p.items() if v[-1] != "tiny"},
            "wide coverage",
        )

    temp = OUT.with_suffix(".tmp")
    temp.write_bytes(chosen.read_bytes())
    temp.replace(OUT)
    rc = verify(OUT, vm["score"])
    check(digest(OUT) == stages[-1]["sha256"], "publication checksum")
    family = {}
    detail = []
    for k, (s, t, limit, n, f) in p.items():
        row = {
            "id": k,
            "family": f,
            "targets": len(t),
            "old_ops": warm[k],
            "fused_ops": fused[k],
            "new_ops": new[k],
            "savings": warm[k] - new[k],
            "search_savings": fused[k] - new[k],
            "lower_bound": len(set(t) - set(s)),
        }
        detail.append(row)
        b = family.setdefault(f, Counter())
        b["puzzles"] += 1
        b["improved"] += new[k] < warm[k]
        for col in list(row)[2:]:
            b[col] += row[col]
    for v in family.values():
        v["ops_per_target"] = v["new_ops"] / v["targets"]
    with (HERE / "per_puzzle.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=detail[0])
        w.writeheader()
        w.writerows(detail)
    lb = sum(v["lower_bound"] for v in family.values())
    check(lb == 26898, "lower bound")
    score = sum(new.values())
    records = sum(new[k] < warm[k] for k in new)

    def summarize(keys):
        return {
            "rows": len(keys),
            "baseline": sum(warm[k] for k in keys),
            "final": sum(new[k] for k in keys),
            "saved": sum(warm[k] - new[k] for k in keys),
            "wins": sum(new[k] < warm[k] for k in keys),
        }

    data = {
        "submission": OUT.name,
        "sha256": digest(OUT),
        "submission_sha256": digest(OUT),
        "input_sha256": digest(PUZZLES),
        "verifier_sha256": digest(VERIFY),
        "official_exit_code": rc,
        "score": score,
        "verified_score": score,
        "total_puzzles": len(new),
        "total_targets": 26902,
        "lower_bound": lb,
        "ops_per_target": score / 26902,
        "baseline_score": sum(warm.values()),
        "whole_program_fusion": sum(fused.values()),
        "saved_vs_baseline": sum(warm.values()) - score,
        "saved_vs_fusion": sum(fused.values()) - score,
        "improved_puzzles": records,
        "tied_puzzles": len(new) - records,
        "regressed_puzzles": 0,
        "strict_threshold_gaps": {
            str(x): max(0, score - x + 1) for x in (135000, 125000, 123790, 118811)
        },
        "donors": files,
        "targeted_row_groups": {n: summarize(v) for n, v in groups.items()},
        "rayon_threads": 8,
        "inferred_family_labels": True,
        "family_breakdown": family,
        "top_25_savings": sorted(detail, key=lambda v: (-v["savings"], v["id"]))[:25],
        "python_replay": vm,
        "stages": stages,
    }
    (HERE / "results_grand_hybrid_v4.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )
    (HERE / "python_replay.log").write_text(
        json.dumps(vm, indent=2) + "\n", encoding="utf-8"
    )
    from report import readme

    readme(HERE, data)
    print("Python replay", vm)
    print(
        "Improved",
        records,
        "tied",
        len(new) - records,
        "regressed",
        0,
        "saved vs baseline",
        144701 - score,
    )
    print("Top 3", data["top_25_savings"][:3])


if __name__ == "__main__":
    main()
