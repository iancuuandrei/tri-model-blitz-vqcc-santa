import csv, json, math
from fractions import Fraction

OFFICIAL_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
PRACTICE_PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\practice_puzzles.csv"

def load_puzzles(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["starts"] = json.loads(row["starting_values"])
            row["targets"] = json.loads(row["targets"])
            row["limit"] = int(row["value_limit"])
            rows.append(row)
    return rows

def cf_convergents(a, b, max_den=10**9):
    """Yield (p, q) convergents of a/b."""
    p0, q0 = 0, 1
    p1, q1 = 1, 0
    while b:
        k = a // b
        a, b = b, a % b
        p2, q2 = k * p1 + p0, k * q1 + q0
        if q2 > max_den:
            break
        yield (p2, q2)
        p0, q0 = p1, q1
        p1, q1 = p2, q2

def signed_mod(t, d):
    r = t % d
    if r <= d - r:
        return t // d, r
    else:
        return t // d + 1, -(d - r)

def detect_hidden_divisors(p):
    ts = p["targets"]
    cands = set()
    # 1. Near square roots of targets (and t/k for small k)
    for t in ts:
        s = math.isqrt(t)
        for d in range(-2, 3):
            if s + d > 10:
                cands.add(s + d)
        for k in range(2, 20):
            s2 = math.isqrt(t // k)
            if s2 > 10:
                cands.add(s2)
                cands.add(s2 + 1)
    # 2. Continued fraction convergents of pairs t_i / t_j
    for i in range(len(ts)):
        for j in range(i + 1, len(ts)):
            for num, den in cf_convergents(ts[j], ts[i], max_den=10**7):
                if den >= 1 and num >= 1:
                    x1 = round(ts[i] / den)
                    x2 = round(ts[j] / num)
                    if x1 > 100 and abs(x1 - x2) <= 2:
                        cands.add(x1)
                        cands.add(x2)
    # 3. Also check target values themselves and their small quotients!
    for t in ts:
        if t > 100:
            cands.add(t)
            for k in range(2, 16):
                q, r = signed_mod(t, k)
                if abs(r) <= 1000 and q > 100:
                    cands.add(q)
    # Score candidates by how many targets have tiny signed remainder mod d!
    scored = []
    for d in cands:
        hits = []
        for idx, t in enumerate(ts):
            if t < d // 2:
                continue
            q, r = signed_mod(t, d)
            if q >= 1 and abs(r) <= max(500, d // 1000):
                # More strict: abs(r) <= 5000 and abs(r)*1000 < d
                if abs(r) <= 5000 and abs(r) * 1000 < d:
                    hits.append((idx, q, r))
        if len(hits) >= 2:
            scored.append((len(hits), d, hits))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    # Deduplicate multiples/close values
    kept = []
    for cnt, d, hits in scored:
        if any(abs(d - kd) <= 5 or (d % kd == 0) or (kd % d == 0) for _, kd, _ in kept):
            continue
        kept.append((cnt, d, hits))
        if len(kept) >= 10:
            break
    return kept

official = load_puzzles(OFFICIAL_PUZZLES)
practice = load_puzzles(PRACTICE_PUZZLES)

print("=== HIDDEN APPROXIMATE DIVISORS IN SCORED_0006, 0007, 0008, 0003 ===")
for pid in ["scored_0003", "scored_0006", "scored_0007", "scored_0008"]:
    p = next(x for x in official if x["id"] == pid)
    res = detect_hidden_divisors(p)
    print(f"\n{pid} (starts={p['starts']}, n_tgts={len(p['targets'])}):")
    for cnt, d, hits in res:
        print(f"  d = {d} ({d.bit_length()}b) hits {cnt} targets:")
        for idx, q, r in hits[:8]:
            print(f"    t[{idx:2d}] = {q} * d {r:+d}")

print("\n=== SCANNING ALL 200 PRACTICE PUZZLES FOR HIDDEN APPROXIMATE DIVISORS ===")
from collections import Counter
fam_hits = Counter()
fam_tot = Counter()
fam_tgts_hit = Counter()
fam_tgts_tot = Counter()
for p in practice:
    fam = p["family"]
    fam_tot[fam] += 1
    fam_tgts_tot[fam] += len(p["targets"])
    res = detect_hidden_divisors(p)
    if res:
        fam_hits[fam] += 1
        covered = set()
        for cnt, d, hits in res:
            for idx, q, r in hits:
                covered.add(idx)
        fam_tgts_hit[fam] += len(covered)

for fam in sorted(fam_tot):
    print(f"  {fam:16s}: {fam_hits[fam]:3d}/{fam_tot[fam]:3d} puzzles have hidden approx divisors; {fam_tgts_hit[fam]:4d}/{fam_tgts_tot[fam]:4d} targets covered ({100*fam_tgts_hit[fam]/fam_tgts_tot[fam]:.1f}%)")
