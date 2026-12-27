#!/usr/bin/env python3
import os, sys, numpy as np
os.environ["OMP_NUM_THREADS"] = "2"
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools\v155_src\srcM")
sys.path.append(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools\v155_src\tools")
import invsqrt_fc_g8 as F8, invsqrt_fc_kit as K, invsqrt_fc2_patch_norm as PN

def a_top_m6(cfg):
    base = {6: 12, 7: 10, 8: 8}.get(cfg["m"])
    return None if base is None else base - (5 - int(cfg.get("F1", 5)))
F8.a_top = a_top_m6

base_norm = dict(fc2=["norm"], norm_odd10=1, norm_p1free=1, norm_debt=1, norm_code8=1,
                 narrow=1, opt=1, nocorr=1, hx=0, fe=0, tk=0, c2=0)
PN.apply(F8, base_norm)

def test_div(label, cfg_extra, env_lev=""):
    if env_lev: os.environ["R56_LEV"] = env_lev
    else: os.environ.pop("R56_LEV", None)
    cfg = dict(base_norm, **cfg_extra)
    F8._REL.clear()
    rel = F8.relations(cfg)
    c, regs = F8.build(cfg, ["root", "centre", "div1", "div2"], relations=rel)
    fwd_t = c.toffolis()
    mir = K.Circ.mirror_blocks(list(c.ops), c.blocks) if c.blocks else K.Circ.mirror(list(c.ops))
    und_t = c.toffolis_exp(mir)
    x = F8.sample_x(256)
    sim = K.Sim(len(x), c.next + 2)
    sim.set_word(regs["X"], x)
    sim.run(c.ops)
    yc = sim.get_word(regs["U"], signed=True)
    yr, _, _, _, _ = F8.ref_U(x, cfg)
    ok_y = bool(np.array_equal(yc, yr))
    sim.run(mir)
    ok_x = bool(np.array_equal(sim.get_word(regs["X"]), x))
    others = [w for w in range(c.next) if w not in regs["X"]]
    ok_a = bool(not sim.q[others].any())
    ok_s = bool(not sim.sign.any())
    held1 = len(regs.get("held1", []))
    held2 = len([w for w in regs["u2"] if w not in [regs["dig2"][k_] for k_ in regs["ord2"]] and w not in regs.get("clr2", [])])
    print(f"  {label:26s}: peak={c.peak} live={c.live} held=({held1},{held2}) fwd={fwd_t:5.1f} undo={und_t:5.1f} tot={fwd_t+und_t:5.1f} stages={c.stage_counts()} ok=({ok_y},{ok_x},{ok_a},{ok_s})", flush=True)

test_div("m6 F1=5 std cap36", dict(m=6, F1=5, cap=36, sched1=[0,0,1,2,3,4,5], sched2=[0,0,1,2,3,4,5], bt=5), "")
test_div("m6 F1=5 std cap35", dict(m=6, F1=5, cap=35, sched1=[0,0,1,2,3,4,5], sched2=[0,0,1,2,3,4,5], bt=5), "")
test_div("m6 F1=4 std levJ cap36", dict(m=6, F1=4, cap=36, sched1=[0,0,0,1,2,3,4], sched2=[0,0,0,1,2,3,4], bt=5), "J")
test_div("m6 F1=4 std levJ cap35", dict(m=6, F1=4, cap=35, sched1=[0,0,0,1,2,3,4], sched2=[0,0,0,1,2,3,4], bt=5), "J")
test_div("m6 F1=4 ex  levJ cap36", dict(m=6, F1=4, cap=36, sched1=[0,0,0,0,1,2,3], sched2=[0,0,0,0,1,2,3], bt=5), "J")
test_div("m6 F1=4 ex  levJ cap35", dict(m=6, F1=4, cap=35, sched1=[0,0,0,0,1,2,3], sched2=[0,0,0,0,1,2,3], bt=5), "J")
test_div("m6 F1=4 nolev cap36", dict(m=6, F1=4, cap=36, sched1=[0,0,1,2,3,4,5], sched2=[0,0,1,2,3,4,5], bt=5), "")
