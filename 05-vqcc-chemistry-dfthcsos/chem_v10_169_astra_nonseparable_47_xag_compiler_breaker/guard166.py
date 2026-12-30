# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #169 Clean-Room CPU-Only Guard, Hard <= 220 MB Working Set / <= 240 MB Peak RSS Cap,
and Read-Only Apache-2.0 Path Setup.

Strict Compliance:
  - 100% CPU-ONLY (`CUDA_VISIBLE_DEVICES=""`, ZERO `torch`/`cuda`/`cupy` imports).
  - Single-threaded (`OPENBLAS/MKL/OMP/NUMEXPR/BLIS_NUM_THREADS=1`).
  - Hard Windows Working-Set Cap `<= 220 MB` (`SetProcessWorkingSetSizeEx(..., 220_000_000, 4)`).
  - Hard Peak RSS `<= 240 MB` asserted & logged per process in `logs/peak.jsonl`.
  - 100% Clean-Room Apache-2.0, FeMoCo76o113e (`dfthcsos`) exclusive.
  - NEVER reads/opens/loads `excluded data` or any third-party submission file.
  - NEVER modifies any sibling directory (`#148/#153/#156/#159/#160/#161` or `dfthcsos/`).
"""
from __future__ import annotations

import atexit
import ctypes as ct
import hashlib
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["COUPLED_GPU"] = "0"
for _v in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_v] = "1"

sys.dont_write_bytecode = True

WORK_DIR = Path(__file__).resolve().parent
LOGS_DIR = WORK_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
_PID_TMP = WORK_DIR / "_tmp" / f"p{os.getpid()}"
_PID_TMP.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(_PID_TMP)
os.environ["TMP"] = str(_PID_TMP)

_CAP_BYTES = int(os.environ.get("RSS166", "220000000"))
assert _CAP_BYTES <= 220_000_000, f"Requested working-set cap {_CAP_BYTES} exceeds 220 MB limit"

_K32 = ct.WinDLL("kernel32", use_last_error=True)
_HPROC = ct.c_void_p(-1)


def enforce_ws_cap() -> None:
    if not _K32.SetProcessWorkingSetSizeEx(
        _HPROC, ct.c_size_t(1024 * 1024), ct.c_size_t(_CAP_BYTES), ct.c_ulong(4)
    ):
        raise ct.WinError(ct.get_last_error())


enforce_ws_cap()

SOTA_DIR = WORK_DIR.parent
REPO_DIR = SOTA_DIR.parent
DIR_100 = SOTA_DIR / "chem_astra100_certify_gpu98_260m_allgreen"
DIR_103 = SOTA_DIR / "chem_v9_103_dynamic38_compiler"
DIR_106 = SOTA_DIR / "chem_v9_106_gpu_v9_locking_strike"
DIR_108 = SOTA_DIR / "chem_v9_108_sub185_nonlinear_compiler"
DIR_111 = SOTA_DIR / "chem_v9_111_gpu_15x95_deepfollowers_and_24x63"
DIR_112 = SOTA_DIR / "chem_v9_112_hybrid_compiler_a1501"
DIR_123_EXP = SOTA_DIR / "chem_v10_123_rtx5050_deep_15x95_and_fresh_9x127" / "exports"
DIR_124 = SOTA_DIR / "chem_v10_124_j4_j5_47_streaming_a1588_compiler"
DIR_125 = SOTA_DIR / "chem_v10_125_neon_gl11_orthogonal_l12"
DIR_129 = SOTA_DIR / "chem_v10_129_rtx5050_sub244m_h2i_follower_strike"
DIR_131 = SOTA_DIR / "chem_v10_131_neon_cczif_gl11_tensor_rank_1588_compiler"
DIR_134 = SOTA_DIR / "chem_v10_134_certify_3597ccx_259m12_allgreen"
DIR_136 = SOTA_DIR / "chem_v10_136_neon_l15_zero_carrier_b0_1588_compiler"
DIR_140 = SOTA_DIR / "chem_v10_140_neon_b95_b111_compiler_and_134_shave"
DIR_143 = SOTA_DIR / "chem_v10_143_neon_car5quad_cache89_priority66_compiler"
DIR_146 = SOTA_DIR / "chem_v10_146_rtx5050_r9_r8_lowA_sub243m"
DIR_148 = SOTA_DIR / "chem_v10_148_certify_144_255m_allgreen"
DIR_150 = SOTA_DIR / "chem_v10_150_cpu_softleader_bitplane_and_stiffpack"
DIR_152 = SOTA_DIR / "chem_v10_152_neon_pareto_lambda_and_compiler_bounds"
DIR_153 = SOTA_DIR / "chem_v10_153_neon_b79_compiler_v153_and_batched_cczif"
DIR_156 = SOTA_DIR / "chem_v10_156_cpu_planted_purehigh_v9lock_and_job04dd"
DIR_159 = SOTA_DIR / "chem_v10_159_neon_hybrid_compiler_and_a1219_a1360_repair"
DIR_160 = SOTA_DIR / "chem_v10_160_cpu_gl11_dict_sub190m_breakthrough"
DIR_161 = SOTA_DIR / "chem_v10_161_certify_h4full_b6m22_251m_allgreen"
DIR_A100 = SOTA_DIR / "chem_v10_a100_overnight" / "job04c_winners"

NATIVE_100 = DIR_131 / "native100"
DLL_143_DIR = DIR_143
VERIFIER_DIR = REPO_DIR / "data" / "official" / "verifiers"
KICKMIX_DIR = REPO_DIR.parent / "00-alphaevolve-arena" / "council_invsqrt_v2" / "scripts_astra" / "_km"

INP_134_SUB = DIR_134 / "release" / "submission.npz"
INP_134_TREE = DIR_134 / "release" / "tree_edges.npy"
INP_148_SUB = DIR_148 / "src" / "inputs" / "lower.npz"
INP_148_ZIP = DIR_148 / "release" / "best.zip"
INP_161_ZIP = DIR_161 / "release" / "best.zip"
INP_A100_11_35 = DIR_A100 / "11_127_35" / "candidate.npz"
INP_A100_11_37 = DIR_A100 / "11_127_37" / "candidate.npz"
INP_A100_12_35 = DIR_A100 / "12_111_35" / "candidate.npz"


def assert_cpu_only() -> None:
    bad = [n for n in sys.modules if n in ("torch", "cuda", "cupy") or n.startswith(("torch.", "cuda.", "cupy."))]
    assert not bad, f"CPU-ONLY violation! Forbidden GPU modules imported: {bad}"


def ensure_clean_path(path: str | Path) -> Path:
    p = Path(path).resolve()
    name = p.name.lower()
    if "guarded" in name:
        raise ValueError(f"Clean-room policy forbids inspecting {p}")
    return p


def peak_rss_bytes() -> int:
    v = (ct.c_size_t * 11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(_HPROC, v, ct.sizeof(v))
    val = int(v[1])
    assert val <= 240_000_000, f"Peak RSS {val} exceeded 240 MB hard limit!"
    return val


def _atexit_cleanup() -> None:
    try:
        assert_cpu_only()
        pk = peak_rss_bytes()
        rec = dict(
            ts_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            pid=os.getpid(),
            argv=sys.argv,
            ws_cap_bytes=_CAP_BYTES,
            peak_rss_bytes=pk,
            peak_rss_mb=round(pk / 1e6, 3),
        )
        with open(LOGS_DIR / "peak.jsonl", "a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec, allow_nan=False) + "\n")
    finally:
        shutil.rmtree(_PID_TMP, ignore_errors=True)


atexit.register(_atexit_cleanup)


def sha256_file(path: str | Path) -> str:
    with open(ensure_clean_path(path), "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_dump_json(path: str | Path, obj) -> None:
    p = Path(path).resolve()
    assert p.is_relative_to(WORK_DIR), f"Refusing to write outside #169 workspace: {p}"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist() if hasattr(x, "tolist") else int(x),
        )
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(p)


def setup_apache_paths() -> None:
    """Expose unmodified official verifier, native Windows Kickmix, and read-only Apache-2.0 libraries.

    Injects read-only guard aliases pointing to WORK_DIR (#169) so sibling modules NEVER write
    temporary files or bytecode outside #169 and strictly obey <= 220 MB working set.
    """
    assert_cpu_only()
    os.environ["ASTRA_NATIVE"] = str(NATIVE_100)
    if "guard" not in sys.modules:
        gmod = types.ModuleType("guard")
        gmod.ROOT = DIR_112
        gmod.peak = peak_rss_bytes
        gmod.peak_commit = peak_rss_bytes
        sys.modules["guard"] = gmod

    _exports = (
        "WORK_DIR", "SOTA_DIR", "REPO_DIR", "DIR_100", "DIR_103", "DIR_106",
        "DIR_108", "DIR_111", "DIR_112", "DIR_123_EXP", "DIR_124", "DIR_125",
        "DIR_129", "DIR_131", "DIR_134", "DIR_136", "DIR_140", "DIR_143",
        "DIR_146", "DIR_148", "DIR_150", "DIR_152", "DIR_153", "DIR_156",
        "DIR_159", "DIR_160", "DIR_161",
        "NATIVE_100", "DLL_143_DIR", "VERIFIER_DIR", "KICKMIX_DIR",
        "INP_134_SUB", "INP_134_TREE", "INP_148_SUB", "INP_148_ZIP", "INP_161_ZIP",
        "INP_A100_11_35", "INP_A100_11_37", "INP_A100_12_35",
        "ensure_clean_path", "peak_rss_bytes", "sha256_file", "sha256_bytes",
        "safe_dump_json", "setup_apache_paths", "assert_cpu_only", "enforce_ws_cap",
    )
    for mod_name in ("guard159", "guard153", "guard143", "guard140", "guard136"):
        if mod_name not in sys.modules:
            gm = types.ModuleType(mod_name)
            for attr in _exports:
                setattr(gm, attr, globals()[attr])
            gm.INP_129 = INP_134_SUB
            gm.INP_A100_11 = INP_A100_11_35
            gm.INP_146_EXP = DIR_146 / "exports"
            gm.INP_24_DIAG = DIR_106 / "checks" / "b2joint_3.npz"
            gm.INP_123_THREE = DIR_123_EXP / "three_fit2.npz"
            gm.INP_123_MARGIN = DIR_123_EXP / "margin_fit1.npz"
            gm.INP_123_PAIR111 = DIR_123_EXP / "pair111_fit1.npz"
            sys.modules[mod_name] = gm

    # Priority order: #159 -> #153 -> #143 -> #140 -> #136 -> #131 -> #124 -> #112 -> #103 -> #108 -> official
    for p in (
        DIR_159, DIR_153, DIR_143, DIR_140, DIR_136, DIR_131, DIR_124, DIR_112,
        DIR_103, DIR_108, VERIFIER_DIR, KICKMIX_DIR, SOTA_DIR / "chem_v10_166_neon_compiler_deadcells_3slice_minrank",
    ):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    enforce_ws_cap()


