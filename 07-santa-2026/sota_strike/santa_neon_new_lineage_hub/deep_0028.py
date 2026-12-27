import csv, json, math

PUZZLES = r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv"
puzzles = {}
with open(PUZZLES, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        puzzles[r['id']] = (json.loads(r['starting_values']), json.loads(r['targets']), int(r['value_limit']))

# Deep-dive on scored_0028: check EVERY target against known true hubs AND check T[i] - T[j] AND check factors of quotients!
init, targ, vlim = puzzles['scored_0028']
t = sorted(targ)
hubs = [31741, 473240, 513059, 641103, 11831, 7369]
print("=== scored_0028 ALL 32 targets vs known hubs ===")
for i, x in enumerate(t):
    best = []
    for u in hubs:
        q, r = divmod(x, u)
        if r > u // 2: q += 1; r -= u
        if abs(r) <= 20000:
            best.append((u, q, r))
    # Also check close targets T[i] = c*T[j] + r
    trel = []
    for j in range(i):
        q, r = divmod(x, t[j])
        if r > t[j] // 2: q += 1; r -= t[j]
        if abs(r) <= 100000 and q <= 1000:
            trel.append((j, q, r))
    print(f"T[{i:2d}] ({x.bit_length():2d}b) = {x:<19d} | hubs={best[:2]} | trel={trel[:2]}")

# Wait: what about T[4]=20349252827, T[5]=105147765880, T[7]=130280085816, T[11]=285401129450?
# Check T[7] / T[2]! 130280085816 / 16285005763 = 8.0000024!!
print("\n=== CHECK T[j] = q * (T[i] + s) + r_tiny on scored_0028! ===")
for j in range(len(t)):
    for i in range(j):
        q = round(t[j] / t[i])
        if q < 1 or q > 200: continue
        diff = t[j] - q * t[i]
        # decompose diff = q * s + r_tiny!
        s, r = divmod(diff, q)
        if r > q // 2: s += 1; r -= q
        if abs(s) <= 5000 and abs(r) <= 200:
            print(f"  T[{j:2d}] = {q} * (T[{i:2d}] + {s:+d}) + {r:+d}")
