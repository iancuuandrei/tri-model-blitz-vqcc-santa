import sys, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from inspect_inv import load, cost, stats

P = load('2f35')
K = load('key13')

print('=== PUBLIC 2f35 DIV1_FOLD & DIV2 STRUCTURE ===')
for name, (a, b) in [
    ('PUB DIV1_FOLD fwd', (2000, 5542)),
    ('PUB DIV2 fwd', (5542, 8280)),
    ('PUB DIV2 rev', (23300, 26300)),
    ('PUB DIV1_FOLD rev', (26300, 31200)),
]:
    st = stats(P[a:b])
    print(f"{name:20s} [{a:5d}:{b:5d}] exp={st['expected']:7.3f} static={st['static']:3d} cert={st['certain']:3d} guard={st['guarded']:3d} hmr={st['measurements']:3d} types={st['by_type']}")

print('\n--- Non-standard (T/ROT/Cliff/CSWAP) in 2f35 [1800:9000] and [22000:32000] ---')
for op in P[1800:9000] + P[22000:32000]:
    if op.gate in ('T', 'ROT', 'Cliff', 'CSWAP'):
        print(f"  {op.i:5d}: {op.gate:6s} q={op.q} p={op.p}")

# Now find the exact DIV1, FOLD_K, DIV2 boundaries in 2f35 by checking classical state or gate patterns!
# Specifically check where FOLD_K (Cliff/S gate 1/4 turn for k=9) happens in 2f35, and how many CCX are before/after it!
print('\n--- Detailed product counts around FOLD_K (Cliff gate) in 2f35 ---')
cliffs = [op.i for op in P[1800:9000] if op.gate == 'Cliff']
print('Cliffs in [1800:9000]:', cliffs)
for ci in cliffs:
    print(f'Context around Cliff {ci}:')
    for op in P[ci-15:ci+15]:
        print(f"  {op.i:5d}: {op.gate:6s} q={str(op.q):12s} p={str(op.p):5s} dest={op.dest} cond={op.cond} d={op.depth}")

# Check public DIV2 fwd [5542:8280] and rev [23300:26300] probability breakdown
for name, (a, b) in [
    ('PUB DIV1_FOLD fwd', (2000, 5542)),
    ('PUB DIV2 fwd', (5542, 8280)),
    ('PUB DIV2 rev', (23300, 26300)),
    ('PUB DIV1_FOLD rev', (26300, 31200)),
]:
    prods = [op for op in P[a:b] if op.product]
    from collections import Counter
    cnt = Counter(str(op.p) for op in prods)
    print(f"{name:20s} prob dist: {dict(cnt)}")

# Check our fusion36 DIV1/FOLD/DIV2 exact stats too!
sys.path.insert(0, str(Path(__file__).resolve().parent / 'fusion36'))
from build import make, simplify, K as Kit
from oracle import config
from affine_erase import find as affine_find
from clifford import reduce_circuit

coef = config('root'); coef.setdefault('complement', False)
c, data = make(coef, 'root')
print('\n=== FUSION36 DIV1 & DIV2 WIRE LIVENESS ===')
# Trace wire liveness across DIV1, FOLD_K, DIV2!
print('c.tags:', c.tags)
