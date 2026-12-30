import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import runpy
from pathlib import Path

FOLLOW_END = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end")
TMP_DIR = FOLLOW_END / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMP"] = str(TMP_DIR)
os.environ["TMPDIR"] = str(TMP_DIR)
os.environ["QHDL_SCRIPTS"] = r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts"

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard  # hard <=424 MiB Windows working-set limit BEFORE numerical imports!

WORK = FOLLOW_END / "work"
sys.path.insert(0, str(WORK))
os.chdir(str(WORK))

script = sys.argv[1]
sys.argv = [str(WORK / script)] + sys.argv[2:]
runpy.run_path(str(WORK / script), run_name="__main__")
