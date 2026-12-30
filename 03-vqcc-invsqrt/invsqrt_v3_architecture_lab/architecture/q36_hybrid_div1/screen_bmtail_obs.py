import os, sys, time, math
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f")
for p in (
    ROOT / "architecture" / "q36_hybrid_div1",
    ROOT / "architecture" / "q35_m7_div12",
    ROOT / "architecture" / "q35_q36_u19",
    ROOT / "architecture" / "q36_back_end",
    ROOT / "architecture" / "council58" / "skip",
    ROOT / "architecture" / "council58" / "skip" / "vendor",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from folded import correction
from exception import offset, adjust_pre_div2
from numeric import reference
import endpoint_opt
import main_opt_q36
import exact_lp_3m
import div1_hyb

def phase_t(m):
    if m <= 0:
        return 999.0
    eps = math.pi * m / (2**64) / 33.0
    return 33.0 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

def div2_skip_batch(q, D_in, k_route):
    """Exact bit-for-bit council58/skip DIV2 on 18-bit signed D_in."""
    code = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_route - 7)]
    D = (D_in & ((1 << 18) - 1)) ^ code
    D = np.where(D >= (1 << 17), D - (1 << 18), D)
    d = 2 * q + 1
    V = D.copy()
    z = np.zeros_like(V)
    for j in range(1, 19):
        s = (V < 0).astype(np.int64)
        z = (z << 1) | (1 - s)
        if j <= 9:
            sh = 9 - j
            V = V - (1 - 2 * s) * (d << sh)
        elif j == 10:
            V = 2 * V - (1 - 2 * s) * d
        else:
            t = j - 10
            # skip DIV2 uses exact mux at j=11..18? No, check front.py!
            # Wait: import fast_models.div2_18_fast directly for 100% exactness!
            raise RuntimeError("use div2_18_fast")
    return z

from fast_models import div2_18_fast

N = 3133452
xs = np.arange(1, N + 1, dtype=np.int64)
t0 = time.time()
target, tol = reference(xs)
ofs = offset(xs).astype(np.uint64) << np.uint64(61)
h_cor = correction()
k_route, q_in, _, _, _ = adjust_pre_div2(xs)
print(f"Loaded 3.13M base in {time.time()-t0:.1f}s", flush=True)

# Note: exact div1_hyb_oracle(x) -> (d, v, D18)! Check how div1_hyb computes D18 on x!
# Build exact fast vectorized div1_hyb_k5 matching div1_hyb.py bit-for-bit!
def compute_D18_hyb_k5(xs, cm="s", dc=15):
    # Norm + Root + Centre: exact same as council58/skip!
    k = (22 - np.floor(np.log2(xs)).astype(np.int64)) // 2
    n = xs << (2 * k)
    # Wait: use exact adjust_pre_div2's q_in, and exact r0 = n - 4*q^2 - 4*q - 1?
    # Better: check div1_hyb.div1_hyb_k5_oracle!
    return div1_hyb.div1_hyb_k5_oracle(xs, cm=cm, dc=dc)

# Verify oracle exists; if not, compute from n, q_in directly!
if not hasattr(div1_hyb, "div1_hyb_k5_oracle"):
    from numeric import norm_root_centre
    # Actually let's check what numeric/front exports or compute directly from n, q_in!
    def compute_D18_hyb_k5(xs, cm="s", dc=15):
        # k_orig = (21 - bit_length(x)) // 2? Wait: n in [2^20, 2^22), q in [128, 255], d = 2*q + 1!
        # Note: adjust_pre_div2 handles x=1,2,3,4,14! Let's check:
        # For x >= 1: k_orig = 10 - (bit_length(x) - 1)//2? Wait: for x=1, bl=1, k=10 -> wait k<=9!
        # Use council58/skip/numeric.py's exact front!
        from numeric import norm_root
        k_orig, d_val, n_val = norm_root(xs)
        # Wait let's just check what div1_hyb.py uses in its own self_test!
        raise RuntimeError("check div1_hyb")
