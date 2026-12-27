"""Stage 4: continuation from a feasible block solution to a smaller shape.

python s04_compress_run.py R B C --from baseline|file.npz --minutes m [--target 18.8]
"""
from nla_common import *  # noqa: F401,F403

import argparse
import time

from blockfit import BlockProblem
from compress import baseline_factors, prune
from thc_fast import block_exact_error

ap = argparse.ArgumentParser()
ap.add_argument("R", type=int)
ap.add_argument("B", type=int)
ap.add_argument("C", type=int)
ap.add_argument("--from", dest="src", default="baseline")
ap.add_argument("--minutes", type=float, default=10)
ap.add_argument("--iters", type=int, default=20000)
ap.add_argument("--rank", type=int, default=400)
ap.add_argument("--mu", type=float, default=0.0)
ap.add_argument("--target", type=float, default=None)
ap.add_argument("--tag", default=None)
args = ap.parse_args()
R, B, C = args.R, args.B, args.C
tag = args.tag or f"c_{R}x{B}x{C}"
t0 = time.time()

if args.src == "baseline":
    U, w = baseline_factors()
else:
    d = np.load(args.src)
    U, w = d["U"], d["w"]
if U.shape[:2] != (R, B):
    U, w = prune(U, w, R, B)
print(f"warm start from {args.src} {time.time()-t0:.0f}s", flush=True)
bp = BlockProblem(R, B, C, rank=args.rank, mu=args.mu, sweeps=2)
k = min(B, C)
for r in range(R):
    K = w[r] @ w[r].T
    ev, q = np.linalg.eigh(K)
    F = q[:, -k:] * np.sqrt(np.maximum(ev[-k:], 0))
    bp.K[r] = F @ F.T
U, w = bp.optimize(U, iters=args.iters, minutes=args.minutes, save=WORK / f"s04_{tag}.ckpt.npz", label=tag, log_every=10, target_mha=args.target)
G = load_problem()["G"]
err = block_exact_error(U, w, G)
print(f"{tag} FINAL exact error_2 = {err*1e3:.3f} mHa ({time.time()-t0:.0f}s)")
np.savez(WORK / f"s04_{tag}.npz", U=U, w=w, err2=err)
dump_json(WORK / f"s04_{tag}.json", {"shape": [R, B, C], "src": args.src, "err2_mHa": err * 1e3, "seconds": time.time() - t0})
