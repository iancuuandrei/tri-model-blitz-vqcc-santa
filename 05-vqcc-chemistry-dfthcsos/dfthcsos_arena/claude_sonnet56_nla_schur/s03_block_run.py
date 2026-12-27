"""Stage 3: fit a block-diagonal (R, B, C) factorisation by VarPro L-BFGS.

python s03_block_run.py R B C --init {random,dense,df,file} [--init-file f] [--minutes m]
"""
from nla_common import *  # noqa: F401,F403

import argparse
import time

import inits
from blockfit import BlockProblem
from thc_fast import block_exact_error

ap = argparse.ArgumentParser()
ap.add_argument("R", type=int)
ap.add_argument("B", type=int)
ap.add_argument("C", type=int)
ap.add_argument("--init", default="random")
ap.add_argument("--init-file", default=None)
ap.add_argument("--minutes", type=float, default=10)
ap.add_argument("--iters", type=int, default=20000)
ap.add_argument("--rank", type=int, default=400)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--mu", type=float, default=0.0)
ap.add_argument("--tag", default=None)
args = ap.parse_args()
R, B, C = args.R, args.B, args.C
tag = args.tag or f"{R}x{B}x{C}_{args.init}_s{args.seed}"
t0 = time.time()

if args.init == "random":
    U0 = inits.random_init(R, B, args.seed)
elif args.init == "dense":
    U0 = inits.from_dense(np.load(args.init_file)["U"], R, B, seed=args.seed)
elif args.init == "df":
    U0 = inits.from_df(R, B, C, seed=args.seed)
elif args.init == "file":
    U0 = np.load(args.init_file)["U"]
    assert U0.shape == (R, B, N), U0.shape
else:
    raise SystemExit("bad init")
print(f"init {args.init} done {time.time()-t0:.0f}s", flush=True)

bp = BlockProblem(R, B, C, rank=args.rank, mu=args.mu)
if args.init == "file":
    w0 = np.load(args.init_file).get("w") if "w" in np.load(args.init_file).files else None
    if w0 is not None and w0.shape == (R, B, C):
        bp.K = [w0[r] @ w0[r].T for r in range(R)]
U, w = bp.optimize(U0, iters=args.iters, minutes=args.minutes, save=WORK / f"s03_{tag}.ckpt.npz", label=tag)
G = load_problem()["G"]
err = block_exact_error(U, w, G)
print(f"{tag} FINAL exact error_2 = {err*1e3:.3f} mHa ({time.time()-t0:.0f}s)")
np.savez(WORK / f"s03_{tag}.npz", U=U, w=w, err2=err)
dump_json(WORK / f"s03_{tag}.json", {"shape": [R, B, C], "init": args.init, "err2_mHa": err * 1e3, "seconds": time.time() - t0, "rank": args.rank, "mu": args.mu})
