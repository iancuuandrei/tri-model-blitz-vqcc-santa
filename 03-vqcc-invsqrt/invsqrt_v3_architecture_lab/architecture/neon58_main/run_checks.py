# SPDX-License-Identifier: Apache-2.0
"""Runnable check suite for architecture/neon58_main (MAIN borrow lane on fusion36).

Runs:
  1. Adaptive carry-schedule DP optimality proof (L=3..7, C=2..5) + dirty/Cuccaro comparison.
  2. Unit verification of borrow_w21.py on all 191 reachable (v[0..6], w20) states & 4 HMR modes.
  3. Full 36-qubit KMB build, exact rational ledger, verify_logic, and edges checks.
  4. Optional (--proof): full 3,133,452-input domain.py, audit_cost.py, proof_rewrites.py, branches.py.
"""
import os, sys, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(args):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    env.setdefault(
        "QHDL_SCRIPTS",
        r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts",
    )
    print(f"\n>>> Running: {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, env=env, check=True)


def main():
    proof = "--proof" in sys.argv[1:]
    # 1. Exact adaptive carry DP theorem
    run_step(["exp/opt_carry_dp.py"])
    # 2. Isolated borrow_w21 unit check (all 191 care states x 4 HMR modes)
    run_step([
        "-c",
        "\n".join([
            "import numpy as np",
            "from core import Tape, K",
            "from borrow_w21 import restore_w21_complemented",
            "from exp.find_w21_circuit import get_w21_data",
            "pts, y = get_w21_data()",
            "c = Tape(12); c.free = [9, 10, 11]; c.live = 9",
            "restore_w21_complemented(c, list(range(7)), 7, 8)",
            "assert c.toffolis_exp() == 18.0",
            "for mode in ('zero', 'one', 'r1', 'r2'):",
            "    s = K.Sim(len(pts), 12)",
            "    for j in range(7): s.q[j] = ((pts >> j) & 1).astype(np.uint8)",
            "    s.q[7] = (((pts >> 7) & 1) ^ 1).astype(np.uint8)",
            "    s.q[8] = 0",
            "    st = s.q.copy()",
            "    if mode == 'zero': s.rng = type('R', (), {'integers': lambda self, a, b, n: np.zeros(n, dtype=np.uint8)})()",
            "    elif mode == 'one': s.rng = type('R', (), {'integers': lambda self, a, b, n: np.ones(n, dtype=np.uint8)})()",
            "    else: s.rng = np.random.default_rng(101 if mode == 'r1' else 202)",
            "    s.run(c.ops)",
            "    assert np.array_equal(s.q[:8], st[:8]) and np.array_equal(s.q[9:], st[9:])",
            "    assert np.array_equal(s.q[8], (y ^ 1).astype(np.uint8)) and np.sum(s.sign) == 0",
            "print('borrow_w21 isolated check PASS: 18.0 T, 191 care states x 4 HMR modes, 0 sign')",
        ]),
    ])
    # 3. Full build & checks
    run_step(["build.py"])
    run_step(["ledger.py", "output"])
    run_step(["verify_logic.py"])
    run_step(["edges.py"])
    if proof:
        run_step(["domain.py", "output"])
        run_step(["audit_cost.py", "output"])
        run_step(["proof_rewrites.py", "output"])
        run_step(["branches.py", "output/invsqrt.kmx"])


if __name__ == "__main__":
    main()
