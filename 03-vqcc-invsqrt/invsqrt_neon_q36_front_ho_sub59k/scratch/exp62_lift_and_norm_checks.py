"""Check:
  1. LIFT_ADD (n=11) exact reverse cost with src=[None]*7 (after XORing high[1] into T[4..10]) vs [high[1]]*7!
  2. NORM reverse control-rebuild + HMR: check if exp19b's 7.25 T (vs 8.00 T -> -0.75 T) works cleanly in work_cr/vendor/norm_root.py!
  3. Check if SMALL_N reverse p10, t1_u, t2_u (3 T) + _recreate_excess_P (4 T) can share/save Toffolis!
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
from core import Tape, plus, ONE, NW

print("=== 1. LIFT_ADD (n=11) WITH [high[1]]*7 vs XOR-TO-INCREMENTER [None]*7 ===")
for C in (3, 4, 5):
    for label, mode in [
        ("orig [c0,c1,h0,h1]+[h1]*7", "orig"),
        ("inc  [c0,c1,h0,h1]+[None]*7", "inc"),
        ("inc2 [c0,c1,h0,None]+[None]*7", "inc2"),
    ]:
        c = Tape(36); c.tag("L")
        tgt = list(range(11))
        c0, c1, h0, h1 = 11, 12, 13, 14
        c.alloc(36 - 22 - C)
        if mode == "orig":
            src = [c0, c1, h0, h1] + [h1] * 7
        elif mode == "inc":
            src = [c0, c1, h0, h1] + [None] * 7
        else:
            src = [c0, c1, h0] + [None] * 8
        i0 = len(c.ops)
        # Note: use NW.fwd + NW.game_add directly (same as core.plus!)
        plus(c, src, tgt)
        ops = c.ops[i0:]
        f, r = c.toffolis_exp(ops), c.toffolis_exp(c.rev(ops))
        print(f"  C={C} {label:32s}: fwd={f:5.2f} rev={r:5.2f} tot={f+r:5.2f}", flush=True)

print("\n=== 2. CHECK SPLIT LIFT_ADD (n=3->c3 + n=8) vs SINGLE (n=11) ===")
# What is the cost of plus(n=3->c3) + plus(n=8, cin=c3) vs plus(n=11)?
# Wait: in reverse you'd still need c3! Just check NW.game_add cost for ALL n=4..14 and C=2..8!
print("NW.game_add (rev of n-bit plus with L=n-1 carries, C free wires):")
print("  n\\C |    C=2     C=3     C=4     C=5     C=6     C=7     C=8")
for n in range(6, 15):
    vals = []
    for C in range(2, 9):
        c = Tape(36); c.tag("T")
        tgt = list(range(n))
        src = list(range(n, min(2*n, 22)))
        if len(src) < n: src += [None]*(n - len(src))
        c.alloc(36 - 22 - C)
        i0 = len(c.ops)
        try:
            plus(c, src, tgt)
            ops = c.ops[i0:]
            f, r = c.toffolis_exp(ops), c.toffolis_exp(c.rev(ops))
            vals.append(f"{r:7.2f}")
        except Exception:
            vals.append("    ERR")
    print(f"  n={n:2d}| " + " ".join(vals))
