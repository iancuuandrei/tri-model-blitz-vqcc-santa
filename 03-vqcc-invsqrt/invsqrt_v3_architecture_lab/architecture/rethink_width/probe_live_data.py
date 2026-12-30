import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f")
F36 = ROOT / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

import build as f36_build
import oracle, angles, idle, numeric, folded, router, exception
import invsqrt_fc_narrow as NW

OUT_DIR = ROOT / "architecture" / "rethink_width"

def section(title):
    print(f"\n{'='*72}\n{title}\n{'='*72}", flush=True)

# 1. Exact fusion36 stage & row census + NW.plan table
section("1. FUSION36 EXACT STAGE CENSUS & NW.PLAN(L, C) TABLE")
cfg = oracle.config("root")
cfg.setdefault("complement", False)
c, data = f36_build.make(cfg, "root")
print(f"fusion36 raw estimate={data['estimate']}, peak={c.peak}")
for nm, n_entry, pk, ft, rt in data["stages"]:
    print(f"  {nm:10s} entry={n_entry:2d} peak={pk:2d} fwd={ft:6.2f} rev={rt:6.2f} tot={ft+rt:6.2f}")

print("\nNW.plan(L, C) expected T table:")
header = "  L \\ C | " + " ".join(f"C={C:<4d}" for C in range(2, 9))
print(header)
print("  " + "-" * len(header))
for L in range(1, 13):
    vals = []
    for C in range(2, 9):
        p = NW.plan(L, C)
        vals.append(f"{p[1]:6.2f}" if p[0] is not None else "  None")
    print(f"  L={L:2d}  | " + " ".join(vals))

# 2. Check U[0] (slot) and what happens if U[0] is dropped / replaced by 0 or affine function
section("2. U[0] (SLOT) STRUCTURE & PRECISION IMPACT OF DROPPING U[0] / CARRY[0]")
h_cor = folded.correction()
print("h_cor & 1 vs index & 1 mismatch count:", int(np.sum((h_cor & 1) != (np.arange(4096) & 1))))
# Check exact formula for h_cor & 1
idx = np.arange(4096)
for bit in range(12):
    m = int(np.sum((h_cor & 1) != ((idx >> bit) & 1)))
    if m in (0, 4096):
        print(f"  h_cor & 1 == ((idx >> {bit}) & 1) ^ {int(m==4096)}")

# Sample check across full domain in batches for U[0]=0 vs U[0]=h_cor&1 vs U[0]=folded_bit
N = 3133452
ta_all = np.empty(N, np.uint64)
# Check slack on a representative batch + edge cases first (fast!)
rng = np.random.default_rng(123)
xs = np.unique(np.concatenate([
    np.arange(1, 65536, dtype=np.int64),
    rng.integers(65536, N + 1, 100000, dtype=np.int64),
    np.array([N - 10, N - 1, N, 521286], dtype=np.int64),
]))
k, q, P, D_in, _ = exception.adjust_pre_div2(xs)
u = 2 * P + h_cor[(P >> 7) + 2048]
fb = idle.folded_bit(q, u, k)
u_adj = u ^ fb
y_ref, r_ref = numeric.main(q, u_adj)

def eval_phase(xs, y, k):
    w = router.observable(y, k)
    ta, to = numeric.reference(xs)
    z = ((w.astype(np.uint64) << 28) + (exception.offset(xs).astype(np.uint64) << 61) - ta).view(np.int64)
    e = z + cfg["bias"] + ((w[:, None] >> np.arange(33)) & 1) @ np.array(cfg["delta"], dtype=np.int64)
    slack = to - np.abs(e)
    return slack, w

sl_ref, _ = eval_phase(xs, y_ref, k)
print(f"Baseline fusion36 (sample {len(xs)}): min_slack={sl_ref.min()}, fails={int((sl_ref<=0).sum())}")

# Test setting U_adj bit 0 to 0 (no slot wire!), or 1, or P[7] (unadjusted), or U[1]
for name, u_test in [
    ("u_even (u & ~1, no slot, no idle)", u & ~1),
    ("u_odd  (u | 1)", u | 1),
    ("u_raw  (u, no idle)", u),
    ("u_adj_even (u_adj & ~1)", u_adj & ~1),
    ("u_adj_odd  (u_adj | 1)", u_adj | 1),
    ("u_from_Tnew0 ((u & ~1) ^ ((u >> 8) & 1))", (u & ~1) ^ ((u >> 8) & 1)),
    ("u_from_Tnew0_adj (((u & ~1) ^ ((u >> 8) & 1)) ^ fb)", ((u & ~1) ^ ((u >> 8) & 1)) ^ fb),
]:
    yt, rt = numeric.main(q, u_test)
    sl, _ = eval_phase(xs, yt, k)
    fails = int((sl <= 0).sum())
    worst_i = int(np.argmin(sl))
    print(f"  {name:52s}: min_slack={int(sl[worst_i]):11d} fails={fails:5d} worst_x={int(xs[worst_i])}")

# 3. Check exact relationship between reg[13..23] and v[0..6] at BM entry, and END bits
section("3. LIVE DATA REDUNDANCY IN BM_HEAD / BM / END (34 -> 32/31 WIRES?)")
# Compute exact BM state at t=13 (after BM_HEAD), t=12, t=0, and END
d = 2 * q + 1
v_bits = q - 128
# Check top bits of y = y_ref (25 bits: bits 0..24) vs v_bits (7 bits: q15..q21)
# Check how many distinct (v, y_top) states exist for top k bits of y!
for top_k in range(1, 10):
    y_top = y_ref >> (25 - top_k)
    pairs = np.unique((v_bits << top_k) | y_top)
    print(f"  (v[7], y[{25-top_k}..24] ({top_k} bits)): {len(pairs):5d} reachable states out of {1<<(7+top_k)} (log2={np.log2(len(pairs)):.3f})")

# Check for each bit of v (q15..q21), is it uniquely determined by y[lo..24] + remaining v bits?
print("\nUnique recoverability of single v bits from high y bits + other v bits (on sample):")
for b in range(7):
    vb = (v_bits >> b) & 1
    other_v = (v_bits & ~(1 << b))
    # compress other_v to 6 bits
    other_v6 = (v_bits & ((1 << b) - 1)) | ((v_bits >> (b + 1)) << b)
    for lo in (22, 21, 20, 19, 18, 17, 16):
        y_hi = y_ref >> lo
        key = (other_v6 << (25 - lo)) | y_hi
        # check conflicts
        order = np.argsort(key)
        ks = key[order]
        vs = vb[order]
        same = ks[1:] == ks[:-1]
        conf = int(np.sum(same & (vs[1:] != vs[:-1])))
        if conf == 0:
            n_states = int(1 + np.sum(~same))
            print(f"  v[{b}] (q{15+b}) determined by (other_v[6], y[{lo}..24])! care_states={n_states}")
            break

# Also check: at BM entry (t=13), R13 = (2^27 + u_adj) - Q_hi * (2^13 * d).
# How many wires does (reg[13..23], v[0..6]) occupy vs reachable states?
rem = (1 << 27) + u_adj - 3 * d * (1 << 17)
qs_head = []
for t in (16, 15, 14, 13):
    s = (rem >= 0).astype(np.int64)
    qs_head.append(s)
    rem = rem - (2 * s - 1) * (d << t)
# rem is now R13, divisible by 1, bits 13..22 hold floor(R13/2^13) in 10-bit two's complement!
r13_hi = (rem >> 13) & 0x3FF
w22 = qs_head[3] # sign of t=13? wait let's check
# Check exact bit positions of y_ref vs qs_head
y_check = (1 << 24) # wait let's compute y_head
rem_t = rem.copy()
y_bits = list(qs_head)
for t in range(12, -1, -1):
    s = (rem_t >= 0).astype(np.int64)
    y_bits.append(s)
    rem_t = rem_t - (2 * s - 1) * (d << t)
# Check how many states (v, r13_hi) has!
states_vr13 = np.unique((v_bits << 10) | r13_hi)
print(f"\nAt BM entry (t=13): (v[7], R13_hi[10]) = 17 wires -> {len(states_vr13)} states (log2={np.log2(len(states_vr13)):.3f})")
states_vr13_w = np.unique((((v_bits << 10) | r13_hi) << 1) | qs_head[3])
print(f"At BM entry (t=13): (v[7], R13_hi[10], y13[1]) = 18 wires -> {len(states_vr13_w)} states (log2={np.log2(len(states_vr13_w)):.3f})")

# Check if ANY bit of v[0..6] is determined by (other_v, R13_hi) or (other_v, y16..y13)!
print("\nCan any v[b] be released BEFORE BM? Check (other_v, R13_hi, y13..y16):")
yhead_pack = (qs_head[0] << 3) | (qs_head[1] << 2) | (qs_head[2] << 1) | qs_head[3]
for b in range(7):
    vb = (v_bits >> b) & 1
    other_v6 = (v_bits & ((1 << b) - 1)) | ((v_bits >> (b + 1)) << b)
    for name, extra, ebits in [
        ("y16..13 (4b)", yhead_pack, 4),
        ("y13 (1b) + R13_hi[9] (sign)", (qs_head[3] << 1) | ((r13_hi >> 9) & 1), 2),
        ("R13_hi (10b)", r13_hi, 10),
        ("y13 + R13_hi (11b)", (qs_head[3] << 10) | r13_hi, 11),
    ]:
        key = (other_v6 << ebits) | extra
        order = np.argsort(key)
        ks, vs = key[order], vb[order]
        conf = int(np.sum((ks[1:] == ks[:-1]) & (vs[1:] != vs[:-1])))
        if conf == 0:
            print(f"  v[{b}] determined by (other_v6, {name})!")

# 4. Check GF(2) affine/quadratic structure of g=[k>=4] under next's selector!
section("4. CHECKING SCALE CODE g=[k>=4] DECODABILITY (PARITY / DEGREE / RANK)")
# Load selector.json from architecture/next
sel_cfg = json.loads((ROOT / "architecture" / "next" / "selector.json").read_text())
def eval_sel(u_w, q_w):
    res = np.zeros_like(u_w)
    for nm in sel_cfg["affine"]:
        res ^= ((u_w if nm[0]=="u" else q_w) >> int(nm[1:])) & 1
    ctrl = ((u_w if sel_cfg["control"][0]=="u" else q_w) >> int(sel_cfg["control"][1:])) & 1
    oth = np.zeros_like(u_w)
    for nm in sel_cfg["other_input"]:
        oth ^= ((u_w if nm[0]=="u" else q_w) >> int(nm[1:])) & 1
    return res ^ (ctrl & oth)

g_bit = (k >= 4).astype(np.int64)
b_sel = eval_sel(u_adj, q)
v_prime = u_adj + g_bit * (2 * b_sel - 1)
y_p, r_p = numeric.main(q, v_prime)
sl_p, _ = eval_phase(xs, y_p, k)
print(f"next's V' = V + g*(2b-1) on sample: min_slack={sl_p.min()}, fails={int((sl_p<=0).sum())}")
# Check parity of V'[0] vs V[0] vs r_p[0]!
print("  (v_prime ^ u_adj) & 1 == g_bit exact?", bool(np.array_equal((v_prime ^ u_adj) & 1, g_bit)))
# Check how r_p[0] relates to v_prime[0]!
# Wait: in BM_TAIL, r_p[0] = v_prime[0] ^ linear(y, v) ^ MAJ(...)! Let's check!
# Compute exact XOR difference between r_p[0] and r_ref[0] when g_bit == 1:
diff_r0 = (r_p ^ r_ref) & 1
print("  When g=1: fraction where r_p[0] != r_ref[0]:", float(np.mean(diff_r0[g_bit == 1])))
print("  When g=1: fraction where y_p == y_ref:", float(np.mean(y_p[g_bit == 1] == y_ref[g_bit == 1])))
# Check linear correlation / GF(2) separability of g_bit on (y_p[25], v[0..2], r_p[0..1], F[0..1])!
# Wait: check if ANY linear combination of (y_p[0..24], v[0..2], r_p[0..1], F[0..1], 1) predicts g_bit!
# Even better: check if V_prime[0] ^ fb_prime ^ (h_cor_prime & 1) == g_bit!
h_cor_bit_u = (h_cor[(P >> 7) + 2048] & 1)
print("  Check u & 1 == h_cor & 1:", bool(np.array_equal(u & 1, h_cor_bit_u)))
print("  Check u & 1 == (P >> 7) & 1:", bool(np.array_equal(u & 1, (P >> 7) & 1)))
# Wait: how often does (u_adj >> 8) & 1 == (P >> 7) & 1?
print("  Match rate (u >> 8)&1 == (P >> 7)&1:", float(np.mean(((u >> 8) & 1) == ((P >> 7) & 1))))
print("  Match rate (u_adj & 1) ^ fb == (P >> 7)&1:", bool(np.array_equal((u_adj & 1) ^ fb, (P >> 7) & 1)))
# Check how well (v_prime & 1) ^ idle.folded_bit(q, v_prime, k) ^ ((v_prime >> 8) & 1) separates g!
# Note: in V' = V + g*(2b-1), what happens to P >> 7?
# V' >> 8 can only change by carry from bit 0 -> bit 8!
fb_p_k0 = idle.folded_bit(q, v_prime, np.minimum(k, 7) & 3) # using ONLY F[0..1] (2 bits!)
print("  Does idle.folded_bit depend on k bit 2 (F[2])?", "k" in idle.TAPS, idle.TAPS.get("k"))
print("  Match rate fb(q, u, k) == fb(q, v_prime, k&3):", float(np.mean(fb == fb_p_k0)))
print("  Match rate (v_prime & 1) ^ fb(q,v_prime,k&3) ^ ((P>>7)&1) == g_bit:",
      float(np.mean((((v_prime & 1) ^ fb_p_k0 ^ ((P >> 7) & 1)) == g_bit))))
