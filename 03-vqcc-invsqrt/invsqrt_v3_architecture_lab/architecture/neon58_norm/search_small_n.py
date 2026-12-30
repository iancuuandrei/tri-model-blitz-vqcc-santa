"""Search for improved SMALL_N = (n1, n2, n3) that eliminate t1 (Forward -1.0 T) and/or t1_u/t2_u (Reverse -1.0 T)
while preserving EXACT angles.py minimax margin (ZERO downstream changes, ZERO angle changes)!"""
import sys, time
import numpy as np
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')

from numeric import M, reference
from folded import correction
from router import observable
from idle import adjusted
import angles

t0 = time.time()
fit = angles.fit()
print(f"Baseline angles margin = {fit['margin']}, charge = {fit['charge']:.6f}, rot = {fit['rotations']}")
d_ang = np.array(fit['angles'], dtype=np.uint64)
# Check exact phase formula for a given x using angles.py!
# In angles.py: err = ((w << 28) + (offset << 61) - target) + A @ d  (Wait: angles = (1<<(28+j)) + d_j,
# and bias = constant - sum(d_j for inverted). Let's verify on x=1,2,3 with current SMALL_N first!)
from norm_root import SMALL_N
print("Current SMALL_N:", SMALL_N, [bin(v) for v in SMALL_N])

t_ref, tol = reference(np.array([1, 2, 3], dtype=np.int64))
for j in range(3):
    print(f"  x={j+1}: t_ref={int(t_ref[j])}, tol={int(tol[j])} (tol/2^64 = {int(tol[j])/2**64:.3e})")

# Verify exact error of current SMALL_N under fit()!
corr = correction()
mask_bits = np.array(fit['mask'], dtype=np.int64)
delta = np.array(fit['delta'], dtype=np.int64)
bias = int(fit['bias'])

def eval_batch(ns, k_route_val):
    """Return 64-bit unsigned phase contributed by ROOT..END + angles for normalized odd ints ns at k_route_val."""
    ns = np.asarray(ns, dtype=np.int64)
    # Run st_root on normalized ns (k=0 -> no shift!)
    _, _, q, dr = M.norm_root(ns)
    s, _ = M.div1(q, dr)
    D = M.div2_dividend(s, np.zeros_like(ns))
    code = [0, 1, 2][max(0, k_route_val - 7)]
    D_in = D ^ code
    z, _ = M.div2(q, D_in)
    _, P = M.quotient(z)
    u = 2 * P + corr[(P >> 7) + 2048]
    k_arr = np.full_like(ns, k_route_val)
    y, _ = adjusted(q, u, k_arr)
    w = observable(y, k_arr)
    # Exact phase from angles.py:
    # err = ((w << 28) + (oct << 61) - target) + bias + (A - inv) @ delta ... wait:
    # angles.py: A_signed = A - inv; e = ((w<<28) + (oct<<61) - target) + constant;
    # total_err = e + (A - inv) @ delta = (w<<28) + (oct<<61) - target + (constant - inv@delta) + A@delta
    #           = (w<<28) + bias + A@delta + (oct<<61) - target!
    # Wait: compute A @ delta fast!
    A = ((w[:, None] >> np.arange(33, dtype=np.int64)) & 1)
    phi = (w.astype(np.uint64) << np.uint64(28)) + np.uint64(bias & ((1<<64)-1)) + (A @ delta).astype(np.uint64)
    return phi

phi3 = eval_batch(SMALL_N, 8)
oct3 = np.array([7, 4, 3], dtype=np.uint64)
for j in range(3):
    err = int((phi3[j] + (oct3[j] << np.uint64(61)) - np.uint64(int(t_ref[j]))).view(np.int64))
    slack = int(tol[j]) - abs(err)
    print(f"  Verify baseline SMALL_N x={j+1}: err={err}, slack={slack} (margin={fit['margin']})")

# NOW scan ALL odd integers n in [2^20, 2^22) (1,572,864 ints) in chunks for k_route=8!
# Keep every n where min_{oct in 0..7} |phi(n) + oct*2^61 - t_ref[j]| <= tol[j] - margin!
margin = int(fit['margin'])
# Slightly stricter: slack >= margin (so angles.py margin is 100% UNCHANGED!)
t1 = time.time()
valid = {1: {}, 2: {}, 3: {}}  # n -> oct
chunk = 131072
all_odds = np.arange((1 << 20) + 1, 1 << 22, 2, dtype=np.int64)
print(f"\nScanning {len(all_odds)} odd normalized integers at k_route=8...")
for start in range(0, len(all_odds), chunk):
    batch = all_odds[start:start+chunk]
    phi = eval_batch(batch, 8)
    for j in range(3):
        # Difference modulo 2^61 (1/8 turn!)
        diff_u = (np.uint64(int(t_ref[j])) - phi)
        # Round to nearest multiple of 2^61:
        oct_best = ((diff_u + np.uint64(1 << 60)) >> np.uint64(61)) & np.uint64(7)
        err = (phi + (oct_best << np.uint64(61)) - np.uint64(int(t_ref[j]))).view(np.int64)
        ok = (int(tol[j]) - np.abs(err)) >= margin
        if np.any(ok):
            for nv, ov in zip(batch[ok], oct_best[ok]):
                valid[j + 1][int(nv)] = int(ov)

print(f"Scan done in {time.time()-t1:.2f}s! Valid counts at k_route=8 (slack >= margin): "
      f"x=1: {len(valid[1])}, x=2: {len(valid[2])}, x=3: {len(valid[3])}")

# Check ALL Forward-saving pairs (k_s in 0..9 -> diff = 1<<(2k_s+1), 1<<(2k_s), 3<<(2k_s))
# AND ALL Reverse-saving pairs (diff = 1<<19, 1<<18, 3<<18)!
print("\n=== Checking Forward-saving pairs (saves -1.0 T in Forward NORM!) ===")
for ks in range(10):
    p13 = [n3 for n3 in valid[3] if (n3 ^ (1 << (2*ks + 1))) in valid[1]]
    p23 = [n3 for n3 in valid[3] if (n3 ^ (1 << (2*ks))) in valid[2]]
    p12 = [n2 for n2 in valid[2] if (n2 ^ (3 << (2*ks))) in valid[1]]
    if p13 or p23 or p12:
        print(f"  k_s={ks}: n1^n3=1<<{2*ks+1}: {len(p13)}, n2^n3=1<<{2*ks}: {len(p23)}, n1^n2=3<<{2*ks}: {len(p12)}")

print("\n=== Checking Reverse-saving pairs (saves -1.0 T in Reverse NORM!) ===")
r13 = [(n3 ^ (1 << 19), n3) for n3 in valid[3] if (n3 ^ (1 << 19)) in valid[1]]
r23 = [(n3 ^ (1 << 18), n3) for n3 in valid[3] if (n3 ^ (1 << 18)) in valid[2]]
r12 = [(n2 ^ (3 << 18), n2) for n2 in valid[2] if (n2 ^ (3 << 18)) in valid[1]]
print(f"  n1^n3=1<<19: {len(r13)}, n2^n3=1<<18: {len(r23)}, n1^n2=3<<18: {len(r12)}")

# Check SIMULTANEOUS Forward + Reverse (-2.0 T!!)!
print("\n=== Checking SIMULTANEOUS Forward + Reverse (-2.0 T!!)! ===")
for ks in range(10):
    # Case A: n1 = n3 ^ (1<<(2ks+1)) [fwd -1T] AND n2 = n3 ^ (1<<18) [rev -1T]
    bothA = [n3 for n3 in valid[3] if (n3 ^ (1 << (2*ks+1))) in valid[1] and (n3 ^ (1 << 18)) in valid[2]]
    # Case B: n2 = n3 ^ (1<<(2ks)) [fwd -1T] AND n1 = n3 ^ (1<<19) [rev -1T]
    bothB = [n3 for n3 in valid[3] if (n3 ^ (1 << (2*ks))) in valid[2] and (n3 ^ (1 << 19)) in valid[1]]
    # Case C: n1 = n2 ^ (3<<(2ks)) [fwd -1T] AND (n2^n3==1<<18 or n1^n3==1<<19) [rev -1T]
    bothC = [n3 for n3 in valid[3] if (n3 ^ (1<<18)) in valid[2] and ((n3 ^ (1<<18)) ^ (3<<(2*ks))) in valid[1]]
    bothD = [n3 for n3 in valid[3] if (n3 ^ (1<<19)) in valid[1] and ((n3 ^ (1<<19)) ^ (3<<(2*ks))) in valid[2]]
    # Case E: n1^n2 == 3<<18 [rev -1T] AND (n1^n3 == 1<<(2ks+1) or n2^n3 == 1<<(2ks)) [fwd -1T]
    bothE = [n3 for n3 in valid[3] if (n3 ^ (1<<(2*ks+1))) in valid[1] and ((n3 ^ (1<<(2*ks+1))) ^ (3<<18)) in valid[2]]
    bothF = [n3 for n3 in valid[3] if (n3 ^ (1<<(2*ks))) in valid[2] and ((n3 ^ (1<<(2*ks))) ^ (3<<18)) in valid[1]]
    tot = len(bothA)+len(bothB)+len(bothC)+len(bothD)+len(bothE)+len(bothF)
    if tot:
        print(f"  k_s={ks}: A={len(bothA)} B={len(bothB)} C={len(bothC)} D={len(bothD)} E={len(bothE)} F={len(bothF)}")
        for tag, lst in [('A',bothA),('B',bothB),('C',bothC),('D',bothD),('E',bothE),('F',bothF)]:
            if lst:
                n3 = lst[0]
                print(f"    Sample {tag}: n3={n3} (oct3={valid[3][n3]})")

# Also print best sample single-side wins (checking octants for 0 direct-T overhead!)
print("\n=== Sample Forward-only / Reverse-only hits with matching octants ===")
for ks in [8, 9, 7, 6, 5, 4, 3, 2, 1, 0]:
    for n3 in valid[3]:
        n1 = n3 ^ (1 << (2*ks+1))
        if n1 in valid[1]:
            o1, o3 = valid[1][n1], valid[3][n3]
            if (o1 & 1) == (o3 & 1):  # NO extra T gate needed for x=1 vs x=3!
                print(f"  FWD k_s={ks} (no extra T): n1={n1}(oct={o1}), n3={n3}(oct={o3})")
                break
for n1, n3 in r13[:5]:
    print(f"  REV r13: n1={n1}(oct={valid[1][n1]}), n3={n3}(oct={valid[3][n3]})")
for n2, n3 in r23[:5]:
    print(f"  REV r23: n2={n2}(oct={valid[2][n2]}), n3={n3}(oct={valid[3][n3]})")
for n1, n2 in r12[:5]:
    print(f"  REV r12: n1={n1}(oct={valid[1][n1]}), n2={n2}(oct={valid[2][n2]})")
