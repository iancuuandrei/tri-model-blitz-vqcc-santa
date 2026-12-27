"""Certify the clean-room deliverable.

1. Copies pool/best.csv (under the pool lock) to submission_cleanroom_opus55.csv.
2. Replays every row with tools/elf.py and runs the official verifier (elf-calc.exe verify).
3. Canonical SHA-256 audit: json.loads(program) re-encoded compactly (original instruction/operand order, no id),
   compared with every program (any id) of zikuanqi-santa/submission.csv and yeshenyue-santa/data/best_verified.csv.
4. Counts rows that strictly beat / tie / trail the public numeric lengths (zikuanqi and best public), and the
   seed (138,930) comparison. Writes certify.json, sha256 tables and per-row lengths.
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from elf import load_puzzles, simulate  # noqa: E402
from pool import PUZZLES, PUBLIC_REFS, ROOT, SEED, PoolLock, canon, public_lengths, read_csv_progs  # noqa: E402

VERIFIER = r"D:\tri-model-blitz\03-santa-2026-elf-calc\target\release\elf-calc.exe"
OUT = os.path.join(ROOT, "submission_cleanroom_opus55.csv")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    with PoolLock():
        shutil.copyfile(os.path.join(ROOT, "pool", "best.csv"), OUT + ".tmp")
    os.replace(OUT + ".tmp", OUT)
    puz, order = load_puzzles(PUZZLES)
    sub = read_csv_progs(OUT)
    assert list(sub.keys()) == order, "row order/ids must match puzzles.csv"
    bad = 0
    total = 0
    for pid in order:
        ok, msg, n = simulate(puz[pid], sub[pid])
        if not ok:
            bad += 1
            print("BAD", pid, msg)
        total += n
    v = subprocess.run([VERIFIER, "verify", "--input", PUZZLES, "--submission", OUT], capture_output=True, text=True)
    vlog = (v.stdout + v.stderr).strip()
    with open(os.path.join(ROOT, "logs", "verify_final.txt"), "w") as f:
        f.write(vlog + "\n")
    # canonical audit
    ours = {pid: hashlib.sha256(canon(sub[pid]).encode()).hexdigest() for pid in order}
    refs = {}
    for name, path in PUBLIC_REFS.items():
        rp = read_csv_progs(path)
        hs = {pid: hashlib.sha256(canon(pr).encode()).hexdigest() for pid, pr in rp.items()}
        allh = {}
        for pid, h in hs.items():
            allh.setdefault(h, []).append(pid)
        same = sum(1 for pid in order if hs.get(pid) == ours[pid])
        anyid = sum(1 for pid in order if ours[pid] in allh)
        refs[name] = {"reference_file_sha256": sha_file(path), "reference_rows": len(rp), "same_id_matches": same,
                      "any_id_matches": anyid}
    with open(os.path.join(ROOT, "logs", "final_sha256.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "length", "canonical_sha256"])
        for pid in order:
            w.writerow([pid, len(sub[pid]), ours[pid]])
    pub = public_lengths()
    seed = read_csv_progs(SEED)
    beat_z = sum(1 for p in order if len(sub[p]) < pub[p][0])
    tie_z = sum(1 for p in order if len(sub[p]) == pub[p][0])
    beat_b = sum(1 for p in order if len(sub[p]) < pub[p][1])
    tie_b = sum(1 for p in order if len(sub[p]) == pub[p][1])
    improved = sum(1 for p in order if len(sub[p]) < len(seed[p]))
    worse = sum(1 for p in order if len(sub[p]) > len(seed[p]))
    strict = [p for p in order if len(sub[p]) < pub[p][0]]
    with open(os.path.join(ROOT, "logs", "strict_beats.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "ours", "zikuanqi_len", "best_public_len"])
        for p in strict:
            w.writerow([p, len(sub[p]), pub[p][0], pub[p][1]])
    # value-set similarity to the public programs (evidence of independent lineage; small puzzles can converge)
    def vset(puzz, prog):
        regs = [None] * 48
        for k, x in enumerate(puzz["start"]):
            regs[k] = x
        out = set()
        for op, a, b, d in prog:
            x, y = regs[a], regs[b]
            r = x + y if op == "+" else x - y if op == "-" else x * y if op == "*" else x // y
            regs[d] = r
            out.add(r)
        return out
    zik = read_csv_progs(PUBLIC_REFS["zikuanqi"])
    jac = []
    for pid in order:
        A = vset(puz[pid], sub[pid])
        B = vset(puz[pid], zik[pid])
        jac.append((len(A & B) / max(1, len(A | B)), pid, len(sub[pid])))
    jac_big = [j for j in jac if j[2] >= 100]
    similarity = {
        "metric": "Jaccard of computed value sets vs zikuanqi, same puzzle",
        "mean_all": round(sum(j[0] for j in jac) / len(jac), 4),
        "mean_len_ge_100": round(sum(j[0] for j in jac_big) / max(1, len(jac_big)), 4),
        "max_len_ge_100": round(max((j[0] for j in jac_big), default=0), 4),
        "rows_over_0_5": sum(1 for j in jac if j[0] > 0.5),
        "rows_over_0_5_len_ge_100": sum(1 for j in jac_big if j[0] > 0.5),
    }
    rec = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "value_set_similarity": similarity,
        "file": os.path.basename(OUT), "sha256": sha_file(OUT), "rows": len(order), "score_replay": total,
        "replay_bad_rows": bad, "verifier": vlog,
        "verifier_ok": v.returncode == 0 and "VERIFIED" in vlog,
        "seed_score": sum(len(seed[p]) for p in order), "saved_vs_seed": sum(len(seed[p]) for p in order) - total,
        "rows_improved_vs_seed": improved, "rows_worse_vs_seed": worse,
        "zikuanqi_total": sum(pub[p][0] for p in order), "best_public_total": sum(pub[p][1] for p in order),
        "strictly_beat_zikuanqi": beat_z, "tie_zikuanqi": tie_z, "behind_zikuanqi": len(order) - beat_z - tie_z,
        "strictly_beat_best_public": beat_b, "tie_best_public": tie_b,
        "canonical": "json.loads(program) -> compact JSON (separators ',' ':'), original order, no id, SHA-256",
        "references": refs,
    }
    with open(os.path.join(ROOT, "certify.json"), "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps({k: rec[k] for k in ("score_replay", "replay_bad_rows", "verifier_ok", "saved_vs_seed",
                                            "strictly_beat_zikuanqi", "tie_zikuanqi", "references", "value_set_similarity")}, indent=1))
    print(vlog)


if __name__ == "__main__":
    main()
