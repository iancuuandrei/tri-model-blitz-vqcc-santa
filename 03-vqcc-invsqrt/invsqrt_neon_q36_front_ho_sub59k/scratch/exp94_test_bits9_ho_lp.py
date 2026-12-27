"""TEST THE NUCLEAR HO BREAKTHROUGH: bits=9 (L=P[0..7], T=P[8..18]) ON FULL 3,133,452-INPUT EXACT LP!!
If bits=9 passes LP with good margin:
  - C = (2*L + h(T)) >> 9 lies in [-1, +4] (ONLY 2 upper bits b1, b2 instead of 3!)
  - NO carry[1], NO RECOVER (-8.50 T!), LIFT_ADD drops from n=11/C=3 (24.25 T) to n=10/C=4 (20.00 T)!
  - Total HO crashes from 134.75 T -> ~118-123 T (-12 to -17 T!!)
Tests spec(bits=9, depth=13, clock=4, shift, phase) for shift in -8..+4, phase in 0,1,
AND ALSO tests keeping depth=13 with exact parity on P[7] (or P[8])!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from screen import Chart
from router import observable
from exception import offset, adjust_pre_div2
from numeric import main
from hsearch import spec
from folded import correction

ch = Chart('root')
# Baseline LP
h0 = correction()
x255 = np.arange(1, 256, dtype=np.int64)
k255, q255, p255, _, _ = adjust_pre_div2(x255)
off255 = offset(x255).astype(np.uint64) << 61

def eval_h_table(h4096, label):
    """Evaluate any 4096-entry table h(P>>7) on ALL 3,133,452 inputs with exact LP!"""
    t0 = time.time()
    ch.prepare(h4096, (0, 1, 3, 2), 4)
    if ch.wrap > 0:
        print(f"  {label:38s}: WRAP ({ch.wrap} wraps)", flush=True)
        return None
    for i in range(0, 1048576, 65536):
        ix = slice(i, i + 65536)
        ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
    ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
    u255 = 2 * p255 + h4096[(p255 >> 7) + 2048]
    if np.any((u255 >= 524288) | (u255 < -524288) | ((u255 ^ p255) < 0)):
        print(f"  {label:38s}: WRAP255", flush=True)
        return None
    y255, _ = main(q255, u255)
    ch.w[:255] = observable(y255, k255)
    ch.error[:255] = ((ch.w[:255].astype(np.uint64) << 28) + off255 - ch.tar[:255]).view(np.int64)
    r = ch.lp(drop=0, mask=0, stop=True)[0]
    dt = time.time() - t0
    if r['rejected']:
        print(f"  {label:38s}: REJECTED ({dt:.1f}s)", flush=True)
        return None
    print(f"  *** PASS {label:32s}: m={r['margin']:10,d} C_rot={r['charge']:.4f} (dRot={r['charge']-base_c:+.3f}) x={r['worst_x']} ({dt:.1f}s) ***", flush=True)
    return r

# Baseline
ch.prepare(h0, (0, 1, 3, 2), 4)
for i in range(0, 1048576, 65536):
    ix = slice(i, i + 65536)
    ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
u255 = 2 * p255 + h0[(p255 >> 7) + 2048]
y255, _ = main(q255, u255)
ch.w[:255] = observable(y255, k255)
ch.error[:255] = ((ch.w[:255].astype(np.uint64) << 28) + off255 - ch.tar[:255]).view(np.int64)
r0 = ch.lp(drop=0, mask=0, stop=True)[0]
base_c = r0['charge']
print(f"Baseline (bits=8, sh=-3): m={r0['margin']:,} C_rot={base_c:.6f}", flush=True)

# Expand 2048-entry bits=9 table (indexed by P>>8 + 1024) to 4096-entry table (indexed by P>>7 + 2048)!
# Note: (P >> 8) == (P >> 7) >> 1, so entry t in [-2048..2047] uses h9[(t >> 1) + 1024]!
print("\n=== 1. Testing bits=9 (L=P[0..7], T=P[8..18]) with spec(9, 13, 4, shift, phase) ===", flush=True)
for sh in range(-8, 1):
    for ph in (0, 1):
        h9 = spec(9, 13, 4, sh, ph)  # length 2048, indexed by (P>>8) + 1024
        # Expand to 4096 (depends ONLY on P>>8, parity forced to (P>>8) ^ ph!)
        h4096 = np.repeat(h9, 2)
        eval_h_table(h4096, f"bits=9 d=13 sh={sh:+d} ph={ph}")

print("\n=== 2. Testing bits=9 WITHOUT parity flip on T[0] (just raw pair sum + cube + sh, even/odd)! ===", flush=True)
# Wait: with bits=9, slot = c0 ^ T_new[0] = T_old[0] = P[8], which IS bit 0 of (P >> 8)!
# So spec(9, ...) ALREADY matches slot = c0 ^ P_new[8] = P_old[8]!!
# What about depth=14 with bits=9 (just 1 extra pair? wait: at bits=9, j<=11, i+j<=14 adds pairs (3,11),(4,10),(5,9),(6,8))?
for sh in (-6, -5, -4, -3):
    h9 = spec(9, 14, 4, sh, 0)
    h4096 = np.repeat(h9, 2)
    eval_h_table(h4096, f"bits=9 d=14 sh={sh:+d} ph=0")

print("\n=== 3. Testing bits=9 where parity is forced to P[7] (Wait: P[7] is in L, not T!) -> check pure rounding without parity force! ===", flush=True)
t9 = np.arange(-1024, 1024, dtype=np.int64)
def z9(i): return (t9 < 0).astype(np.int64) if i == 1 else (~t9 >> (11 - i)) & 1
w9 = np.full(2048, 2048, dtype=np.int64)
for i in range(1, 12):
    for j in range(i + 1, 12):
        if i + j <= 13:
            w9 -= (z9(i) ^ z9(j)) << (13 - i - j)
u9 = sum((1 - 2 * z9(j)) * 2.0 ** (19 - j) for j in range(1, 5))
cub9 = np.rint(u9**3 / 2**54).astype(np.int64)
for sh in (-6, -5, -4, -3):
    h4096 = np.repeat(w9 + cub9 + sh, 2)
    eval_h_table(h4096, f"bits=9 raw(no parity) sh={sh:+d}")
