"""Exact row-by-row Toffoli ledger for ALL Lane-2 stages + FIVE adder cost table + LIFT_ADD analysis."""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
from core import Tape, plus, ONE, NW
from folded import overflow
import build

# 1. Exact FIVE adder cost table
print("=== 1. FIVE ADDER COST TABLE (Q=36: 6 free at n=8, 5 free at n=9) ===")
for kind in ('overflow', 'plus'):
    for n, sl in [(8, 5), (8, 6), (8, 8), (9, 8), (9, 9)]:
        row = []
        for held in (0, 1, 2, 3, 4):
            c = Tape(36)
            c.tag("T")
            # Tape(36) starts with 22 wires [0..21] live!
            # In FIVE: 29 live before c0 (F=3, v=7, P=19) -> 7 free; after c0 -> 6 free; after c1 -> 5 free.
            L = list(range(7))
            T = list(range(7, 19))
            c.alloc(7)   # 22 + 7 = 29 live
            c0 = c.alloc()[0]  # 30 live (6 free)
            tgt = L + [c0]
            if n == 9:
                c1 = c.alloc()[0]  # 31 live (5 free)
                tgt = L + [c0, c1]
            extra = c.alloc(held)
            cin = extra[0] if held > 0 else T[0]
            src = T[:sl]
            try:
                i0 = len(c.ops)
                if kind == 'overflow':
                    overflow(c, src, tgt, cin)
                else:
                    plus(c, src, tgt, cin)
                ops = c.ops[i0:]
                f = c.toffolis_exp(ops)
                r = c.toffolis_exp(c.rev(ops))
                row.append(f"h{held}:{f:.2f}/{r:.2f}={f+r:.2f}")
            except Exception as e:
                row.append(f"h{held}:ERR({type(e).__name__})")
        print(f"  {kind:8s} n={n} sl={sl}: " + "  ".join(row))

# 2. Exact row-by-row Tape audit of DIV1, DIV2, FIVE, LIFT!
print("\n=== 2. ROW-BY-ROW BREAKDOWN FROM CURRENT work_cr ===")
from oracle import config
coef = config('root')
coef.setdefault('complement', False)
c, data = build.make(coef, 'root')
print("Stages:", data["stages"])
print("Estimate:", data["estimate"])
# Check c.rows and stage breakdown
by_tag = {}
for idx, (tag, tgt, src, cin, f_fwd, f_rev, tf, tr) in enumerate(c.rows):
    by_tag.setdefault(tag, []).append((idx, len(tgt), len([s for s in src if s is not None]), cin is not None, f_fwd, f_rev, tf, tr))

for tag in ['DIV1', 'DIV2', 'FIVE', 'LIFT']:
    rows = by_tag.get(tag, [])
    if not rows: continue
    sf = sum(r[6] for r in rows)
    sr = sum(r[7] for r in rows)
    print(f"\n  [{tag}] ({len(rows)} rows, sum fwd={sf:.2f}, rev={sr:.2f}, tot={sf+sr:.2f}, excess rev-fwd={sr-sf:+.2f}):")
    for k, (idx, nt, ns, has_c, ff, fr, tf, tr) in enumerate(rows):
        print(f"    row {k:2d}: n={nt:2d} ns={ns:2d} cin={int(has_c)} free={ff}/{fr}  fwd={tf:5.2f}  rev={tr:5.2f}  tot={tf+tr:5.2f}  (rev-fwd={tr-tf:+.2f})")

# Also check LIFT_ADD specifically with src=[None]*7 vs [high[1]]*7 and C=3,4,5
print("\n=== 3. LIFT_ADD (n=11) vs FREE WIRES & SRC PATTERN ===")
for C in (2, 3, 4, 5):
    for label, src_fn in [
        ("carry+high+[h1]*7", lambda T, h: [T[0], T[1], h[0], h[1]] + [h[1]]*7),
        ("carry+high+[None]*7", lambda T, h: [T[0], T[1], h[0], h[1]] + [None]*7),
        ("all None + cin", lambda T, h: [None]*11),
    ]:
        c2 = Tape(36); c2.tag("L")
        tgt = list(range(11))
        T = [11, 12]
        h = [13, 14]
        c2.alloc(36 - 22 - C)
        i0 = len(c2.ops)
        plus(c2, src_fn(T, h), tgt, T[0] if label.startswith("all None") else None)
        ops = c2.ops[i0:]
        f, r = c2.toffolis_exp(ops), c2.toffolis_exp(c2.rev(ops))
        print(f"  C={C} {label:22s}: fwd={f:5.2f} rev={r:5.2f} tot={f+r:5.2f}")
