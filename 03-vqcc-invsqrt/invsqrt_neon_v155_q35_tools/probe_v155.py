#!/usr/bin/env python3
"""Clean-source workspace setup & stage-by-stage live-wire profiler for V155 (Apache-2.0)."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC_ARCHIVE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_opus55_q35_pebble_lp\src_v155\isr_source\repo\experiments\isr\iterations")
UP758 = SRC_ARCHIVE / "758_isr_leader_public/public_generator/invsqrt"
P769 = SRC_ARCHIVE / "769_isr_764_m9form/package/build"
P772 = SRC_ARCHIVE / "772_isr_769_dial_w8/package/build"

CLEAN = WORK / "v155_src"
SRC = CLEAN / "srcM"
TOOLS = CLEAN / "tools"
DATA = CLEAN / "data"
CFGDIR = CLEAN / "cfg"


def setup():
    if (SRC / ".ready").exists():
        return
    CLEAN.mkdir(parents=True, exist_ok=True)
    for s, d in [
        (UP758 / "src_s18_srcM", SRC),
        (UP758 / "tools", TOOLS),
        (UP758 / "data/r59b0", DATA),
        (UP758 / "cfg", CFGDIR),
        (UP758 / "prog", CLEAN / "prog"),
    ]:
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(s, d, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(P769 / "m9form.json", CLEAN / "m9form.json")
    shutil.copyfile(P769 / "carry_offsets.json", CLEAN / "carry_offsets.json")
    shutil.copyfile(P772 / "dial_recipe.json", CLEAN / "dial_recipe.json")
    # Apply S5LEND patch cleanly to our copy of srcM
    subprocess.run([sys.executable, "-B", str(TOOLS / "s5_inv_h1end_genpatch.py"), str(SRC)], check=True)
    # Install staged q18 program (identical to f9_i1_stack.sh)
    p = json.loads((CLEAN / "prog/dq18c.staged.json").read_text())
    p.setdefault("internal", 0)
    p["target_name"] = "q18"
    (SRC / "fcsup/sc8_q18.prog.json").write_text(json.dumps(p, indent=1))
    (SRC / ".ready").write_text("ok")


def build_and_profile(cap=39, extra_cfg=None, tag_name="v155_base", out_kmx=None):
    setup()
    for k, v in dict(
        R41_XT="MAIN",
        C1ADD="1",
        C1PRED="ctop",
        C1UNDO="1",
        C1MIX="1",
        C1CCZ="1",
        C1MIXBEST="1",
        FCGEN="7,3,0;9,3,1",
        R41_XC="DIV1",
        FXACCCAP="30",
        S5LEND="1",
        R55_NET=str(DATA / "router.json"),
    ).items():
        os.environ[k] = str(v)

    # Patch <HOME> references in invsqrt_fk_epN.py if present
    epn = SRC / "invsqrt_fk_epN.py"
    txt = epn.read_text()
    if "<HOME>/Quantum/tools" in txt:
        epn.write_text(txt.replace("<HOME>/Quantum/tools", str(SRC).replace("\\", "/")))

    sys.path.insert(0, str(SRC))
    sys.path.append(str(TOOLS))
    import invsqrt_fw_fcpolrun as R
    F8, K, w = R.load(str(SRC))
    cfg_raw = json.loads((CFGDIR / "cfg_M.json").read_text())
    cfg_raw["cap"] = cap
    cfg_raw["fc2_src"] = str(SRC)
    cfg_raw["h1c"]["cubprog"] = str(SRC / "cub_rot2e6e_acc.json")
    cfg_raw["_fc18m9"] = str(CLEAN / "m9form.json")
    if extra_cfg:
        for kk, vv in extra_cfg.items():
            if isinstance(vv, dict) and isinstance(cfg_raw.get(kk), dict):
                cfg_raw[kk].update(vv)
            else:
                cfg_raw[kk] = vv
    cfg = R.cfg_for(F8, str(SRC), cfg_raw)
    import invsqrt_fx_xc as XC
    XC.apply(sys.modules["invsqrt_fc_arith"], cfg)

    a = json.loads((DATA / "angles.json").read_text())
    t0 = time.time()
    c, regs = F8.build_full(cfg, [int(t) for t in a["ang"]], [int(t) for t in a["feat"]])
    dt = time.time() - t0
    print(f"=== BUILD {tag_name} (cap={cap}) in {dt:.1f}s ===", flush=True)
    print(f"toffolis_exp={c.toffolis_exp():.3f} static={c.toffolis()} peak={c.peak} next={c.next}", flush=True)
    print(f"stage_peaks={c.stage_peaks}", flush=True)
    print(f"stage_counts={c.stage_counts()}", flush=True)
    print(f"tags={c.tags}", flush=True)
    print(f"regs summary: X={len(regs['X'])} v={regs['v']} F={regs['F']} held1={regs.get('held1')} "
          f"U={len(regs['U'])} word={len(regs['word'])} rest={regs.get('rest')} clr3={regs.get('clr3')}", flush=True)
    print(f"h1c_held={F8.__dict__.get('_fc2_h1c_held')}", flush=True)

    if out_kmx:
        K.KMX_CBLOCKS = False
        kmx_str = K.kmx_text(c, regs["X"])
        Path(out_kmx).write_text(kmx_str, encoding="ascii", newline="\n")
        print(f"wrote {out_kmx} ({len(kmx_str.splitlines())} lines)", flush=True)
    return c, regs, K


if __name__ == "__main__":
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 39
    out = WORK / f"v155_cap{cap}_raw.kmx"
    build_and_profile(cap=cap, tag_name=f"v155_cap{cap}", out_kmx=out)
