"""Shared paths for the Fable Round 2 scripts.

The exact loaders / frame solvers / official cost model live in the Round 1 workspace
(04-google-quantum-vqcc/sota_strike/research_fable52_chem_math); importing fx_common FIRST caps BLAS at 2 threads.
"""
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

HERE = Path(__file__).resolve().parent
WORKSPACE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\research_fable52_chem_math")
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

W12 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave12_allgreen_b7_sub220m\work")
PUBLIC_COMPARATOR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz")
