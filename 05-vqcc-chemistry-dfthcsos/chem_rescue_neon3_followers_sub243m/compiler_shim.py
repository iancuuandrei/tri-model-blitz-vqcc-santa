# SPDX-License-Identifier: Apache-2.0
"""Clean-room read-only shim for #143 compiler modules (ZERO writes outside our workspace!)."""
from __future__ import annotations

import atexit
import ctypes as ct
import hashlib
import json
import os
import shutil
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOTA_DIR = HERE.parent
REPO_DIR = SOTA_DIR.parent
SRC143 = SOTA_DIR / "chem_v10_143_neon_car5quad_cache89_priority66_compiler"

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
NATIVE_100 = DIR_131 / "native100"
VERIFIER_DIR = REPO_DIR / "data" / "official" / "verifiers"
KICKMIX_DIR = REPO_DIR.parent / "00-alphaevolve-arena" / "council_invsqrt_v2" / "scripts_astra" / "_km"

_HPROC = ct.c_void_p(-1)


def install_readonly_guard143(max_rss_bytes: int = 450_000_000) -> None:
    """Install a clean-room `guard143` module in sys.modules pointing ALL temp/write paths to HERE."""
    if "guard143" in sys.modules:
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "-1")
    for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[_v] = "1"
    sys.dont_write_bytecode = True

    pid_tmp = HERE / "_tmp" / f"p{os.getpid()}"
    pid_tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(pid_tmp)
    os.environ["TMP"] = str(pid_tmp)
    atexit.register(lambda p=pid_tmp: shutil.rmtree(p, ignore_errors=True))

    def ensure_clean_path(path: str | Path) -> Path:
        p = Path(path).resolve()
        if p.name.lower() == "guarded.npz":
            raise ValueError("Clean-room policy forbids inspecting guarded.npz")
        return p

    def peak_rss_bytes() -> int:
        v = (ct.c_size_t * 11)()
        assert ct.windll.psapi.GetProcessMemoryInfo(_HPROC, v, ct.sizeof(v))
        val = int(v[1])
        assert val <= max_rss_bytes, f"Peak RSS {val} exceeded {max_rss_bytes / 1e6:.0f} MB limit!"
        return val

    def sha256_file(path: str | Path) -> str:
        with open(ensure_clean_path(path), "rb") as fp:
            return hashlib.file_digest(fp, "sha256").hexdigest()

    def sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def safe_dump_json(path: str | Path, obj) -> None:
        p = Path(path).resolve()
        assert p.is_relative_to(HERE), f"Refusing to write outside Neon Rescue #3 workspace: {p}"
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
        os.environ["ASTRA_NATIVE"] = str(NATIVE_100)
        if "guard" not in sys.modules:
            gmod = types.ModuleType("guard")
            gmod.ROOT = DIR_112
            gmod.peak = peak_rss_bytes
            gmod.peak_commit = peak_rss_bytes
            sys.modules["guard"] = gmod

        for mod_name in ("guard140", "guard136"):
            if mod_name not in sys.modules:
                sys.modules[mod_name] = sys.modules["guard143"]

        for p in (SRC143, DIR_140, DIR_136, DIR_131, DIR_124, DIR_112, DIR_103, DIR_108, VERIFIER_DIR, KICKMIX_DIR):
            sp = str(p)
            if sp not in sys.path:
                sys.path.insert(0, sp)

    g143 = types.ModuleType("guard143")
    g143.WORK_DIR = SRC143  # Read-only DLL lookup (planes143.dll, search_143.dll); all writes/tmp stay in HERE!
    g143.SOTA_DIR = SOTA_DIR
    g143.REPO_DIR = REPO_DIR
    g143.DIR_100 = DIR_100
    g143.DIR_103 = DIR_103
    g143.DIR_106 = DIR_106
    g143.DIR_108 = DIR_108
    g143.DIR_111 = DIR_111
    g143.DIR_112 = DIR_112
    g143.DIR_123_EXP = DIR_123_EXP
    g143.DIR_124 = DIR_124
    g143.DIR_125 = DIR_125
    g143.DIR_129 = DIR_129
    g143.DIR_131 = DIR_131
    g143.DIR_134 = DIR_134
    g143.DIR_136 = DIR_136
    g143.DIR_140 = DIR_140
    g143.NATIVE_100 = NATIVE_100
    g143.VERIFIER_DIR = VERIFIER_DIR
    g143.KICKMIX_DIR = KICKMIX_DIR
    g143.INP_134_SUB = DIR_134 / "release" / "submission.npz"
    g143.INP_134_TREE = DIR_134 / "release" / "tree_edges.npy"
    g143.INP_A100_11 = SOTA_DIR / "chem_v10_a100_overnight" / "job04c_winners" / "11_127_35" / "candidate.npz"
    g143.INP_129 = g143.INP_134_SUB
    g143.INP_24_DIAG = DIR_106 / "checks" / "b2joint_3.npz"
    g143.INP_123_THREE = DIR_123_EXP / "three_fit2.npz"
    g143.INP_123_MARGIN = DIR_123_EXP / "margin_fit1.npz"
    g143.INP_123_PAIR111 = DIR_123_EXP / "pair111_fit1.npz"
    g143.ensure_clean_path = ensure_clean_path
    g143.peak_rss_bytes = peak_rss_bytes
    g143.sha256_file = sha256_file
    g143.sha256_bytes = sha256_bytes
    g143.safe_dump_json = safe_dump_json
    g143.setup_apache_paths = setup_apache_paths
    sys.modules["guard143"] = g143
    setup_apache_paths()
