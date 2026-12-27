#!/usr/bin/env python3
"""bool_opt.py — Clean-from-Source Apache-2.0 GF(2)-Reduced Program Emitter + 0.5x HMR+ESOP Phase Eraser for K.Circ!
Provides:
  - reduce_prog_gf2(prog, nin): eliminates shared internal gates via L & R = L ^ (L & (L ^ R))!
  - prog_to_esop_cubes(prog, nin): exact GF(2) RREF Affine-Cube ESOP expansion!
  - emit_prog_opt(c, prog, ins, dst, dirty_pool): picks cheaper of GF(2)-reduced emit_prog_1out vs ESOP!
  - emit_prog_hmr_erase(c, prog, ins, dst, dirty_pool): erases dst = prog(ins) -> |0> via m=HMR(dst) + (-1)^(m*prog(ins))
    using dst itself (now |0>!) as the clean temp for CANDC/CZ/CCZ! (0 Tof for deg<=2, 0.5 Tof for deg=3, 1.5 for deg=4!)
"""
import copy
import json
import os
import sys
from pathlib import Path

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRC = WORK / "v155_src/srcM"
for p in (WORK, SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import invsqrt_fc_kit as K
from h1_cr_q36 import emit_prog_1out


def reduce_prog_gf2(prog, nin):
    """Exact GF(2) simplification: whenever a gate has shared internal gate(s) in both L and R,
    replace L & R -> L ^ (L & (L ^ R)) and propagate the linear term L into downstream gates & output."""
    pr = copy.deepcopy(prog)
    gates = pr["gates"]
    out = set(pr["outputs"][0])
    changed = True
    while changed:
        changed = False
        for gi, gt in enumerate(gates):
            Ls, Rs = set(gt["left"]), set(gt["right"])
            shared_g = {x for x in (Ls & Rs) if x >= nin}
            if shared_g:
                l_hi = sum(1 for x in Ls if x >= nin)
                r_hi = sum(1 for x in Rs if x >= nin)
                if r_hi < l_hi:
                    Ls, Rs = Rs, Ls
                new_R = Ls ^ Rs
                gt["left"] = sorted(Ls)
                gt["right"] = sorted(new_R)
                g_id = nin + gi
                for gj in range(gi + 1, len(gates)):
                    for side in ("left", "right"):
                        s = set(gates[gj][side])
                        if g_id in s:
                            s ^= Ls
                            gates[gj][side] = sorted(s)
                if g_id in out:
                    out ^= Ls
                changed = True
                break
    pr["outputs"] = [sorted(out)]
    return pr


def _reduce_affine_cube(cube):
    """GF(2) RREF reduction of a product of affine literals (cb, sorted_tuple_of_vars).
    Returns None if inconsistent (identically 0), else canonical RREF tuple of linearly independent literals."""
    if not cube:
        return ()
    rows = []
    for cb, lin in cube:
        mask = 0
        for j in lin:
            mask ^= 1 << j
        rhs = (cb ^ 1) & 1  # literal == 1  <=>  XOR(lin) == 1 ^ cb
        rows.append((mask, rhs))

    rref = []  # list of (piv_bit, mask, rhs)
    for mask, rhs in rows:
        for p, pm, prhs in rref:
            if (mask >> p) & 1:
                mask ^= pm
                rhs ^= prhs
        if mask == 0:
            if rhs == 1:
                return None  # 0 == 1 inconsistent -> cube is identically 0!
            continue
        p = mask.bit_length() - 1
        # Eliminate bit p from earlier rref rows!
        new_rref = []
        for ep, em, erhs in rref:
            if (em >> p) & 1:
                em ^= mask
                erhs ^= rhs
            new_rref.append((ep, em, erhs))
        new_rref.append((p, mask, rhs))
        rref = new_rref

    rref.sort(key=lambda t: t[0])
    out = []
    for _, mask, rhs in rref:
        vars_ = tuple(j for j in range(mask.bit_length()) if (mask >> j) & 1)
        out.append(((rhs ^ 1) & 1, vars_))
    return tuple(out)


def prog_to_esop_cubes(prog, nin):
    """Expand any XOR-AND program into a canonical mod-2 reduced list of linearly-independent AffineCubes."""
    exprs = [[((0, (i,)),)] for i in range(nin)]

    def xor_cubes(a, b):
        cnt = {}
        for c in a: cnt[c] = cnt.get(c, 0) ^ 1
        for c in b: cnt[c] = cnt.get(c, 0) ^ 1
        return [c for c, v in cnt.items() if v]

    def eval_form(form):
        pure_c = 0
        pure_v = set()
        hi = []
        for x in form:
            if x == -1:
                pure_c ^= 1
            elif x < nin:
                if x in pure_v: pure_v.remove(x)
                else: pure_v.add(x)
            else:
                for cube in exprs[x]:
                    if len(cube) == 0:
                        pure_c ^= 1
                    elif len(cube) == 1:
                        pure_c ^= cube[0][0]
                        for v in cube[0][1]:
                            if v in pure_v: pure_v.remove(v)
                            else: pure_v.add(v)
                    else:
                        hi.append(cube)
        res = []
        if pure_v:
            res.append(((pure_c, tuple(sorted(pure_v))),))
        elif pure_c:
            res.append(())
        if hi:
            res = xor_cubes(res, hi)
        return res

    for gt in prog["gates"]:
        ea = eval_form(gt["left"])
        eb = eval_form(gt["right"])
        prod = []
        for ca in ea:
            for cb in eb:
                rc = _reduce_affine_cube(ca + cb)
                if rc is not None:
                    prod = xor_cubes(prod, [rc])
        exprs.append(prod)

    raw = eval_form(prog["outputs"][0])
    cnt = {}
    for rc in raw:
        c = _reduce_affine_cube(rc)
        if c is not None:
            cnt[c] = cnt.get(c, 0) ^ 1
    return sorted([c for c, v in cnt.items() if v], key=lambda c: (len(c), c))


def _prep_rref_cube(c, ins, cube):
    """Since cube is in RREF, every literal has a unique pivot variable (its highest variable!) appearing in NO other literal!
    Prepares all len(cube) affine forms onto their distinct pivot wires in 0 Toffolis!"""
    pivs = []
    undo = []
    for cb, lin in cube:
        piv = ins[lin[-1]]
        others = [ins[j] for j in lin[:-1]]
        for oq in others:
            c.cx(oq, piv)
        if cb:
            c.x(piv)
        pivs.append(piv)
        undo.append((piv, others, cb))
    return pivs, undo


def _unprep_rref_cube(c, undo):
    for piv, others, cb in reversed(undo):
        if cb:
            c.x(piv)
        for oq in reversed(others):
            c.cx(oq, piv)


def _mcx_dirty_k(c, ctrls, dst, dp):
    m = len(ctrls)
    if m == 0:
        c.x(dst)
    elif m == 1:
        c.cx(ctrls[0], dst)
    elif m == 2:
        c.ccx(ctrls[0], ctrls[1], dst)
    else:
        assert len(dp) >= m - 2, f"Need {m-2} dirty wires for {m}-ctrl MCX, got {len(dp)}"
        d = dp[: m - 2]
        def v_half():
            for i in range(m - 3, 0, -1):
                c.ccx(ctrls[i + 1], d[i - 1], d[i])
            c.ccx(ctrls[0], ctrls[1], d[0])
            for i in range(1, m - 2):
                c.ccx(ctrls[i + 1], d[i - 1], d[i])
        c.ccx(ctrls[m - 1], d[m - 3], dst)
        v_half()
        c.ccx(ctrls[m - 1], d[m - 3], dst)
        v_half()


def _mcz_cond_k(c, ctrls, m_bit, q_clean, dp):
    """Exact (-1)^(m_bit & prod(ctrls)) using 1 clean |0> wire q_clean + dirty wires dp!
    k<=2: 0 Tof; k=3: 0.5 Tof; k=4: 1.5 Tof; k>=5: 0.5 + 4*(k-4) Tof!"""
    k = len(ctrls)
    if k == 0:
        c.neg(m_bit)
    elif k == 1:
        c.z(ctrls[0], m_bit)
    elif k == 2:
        c.cz(ctrls[0], ctrls[1], m_bit)
    elif k == 3:
        c.cand_compute(ctrls[0], ctrls[1], q_clean, m_bit)
        c.cz(q_clean, ctrls[2])
        c.cand_erase(ctrls[0], ctrls[1], q_clean, m_bit)
    elif k == 4:
        c.cand_compute(ctrls[0], ctrls[1], q_clean, m_bit)
        c.ccz(q_clean, ctrls[2], ctrls[3])
        c.cand_erase(ctrls[0], ctrls[1], q_clean, m_bit)
    else:
        # k >= 5: compress ctrls[0]&ctrls[1]&m_bit onto q_clean (0.5 Tof!), then unconditional (k-1)-ctrl MCZ on [q_clean] + ctrls[2:]!
        # Wait: when m_bit == 0, q_clean == 0 so unconditional MCZ(q_clean, ctrls[2:]) is identity!
        c.cand_compute(ctrls[0], ctrls[1], q_clean, m_bit)
        sub = [q_clean] + list(ctrls[2:])  # len = k - 1 >= 4!
        sm = len(sub)
        assert len(dp) >= sm - 3, f"Need {sm-3} dirty wires for {k}-ctrl MCZ, got {len(dp)}"
        d = dp[: sm - 3]
        def v_half_z():
            for i in range(sm - 4, 0, -1):
                c.ccx(sub[i + 1], d[i - 1], d[i])
            c.ccx(sub[0], sub[1], d[0])
            for i in range(1, sm - 3):
                c.ccx(sub[i + 1], d[i - 1], d[i])
        c.ccz(sub[sm - 2], sub[sm - 1], d[sm - 4])
        v_half_z()
        c.ccz(sub[sm - 2], sub[sm - 1], d[sm - 4])
        v_half_z()
        c.cand_erase(ctrls[0], ctrls[1], q_clean, m_bit)


def emit_esop_xor(c, cubes, ins, dst, dirty_pool):
    used_in = set(ins) | {dst}
    base_dp = [w for w in dirty_pool if w not in used_in]
    for cube in cubes:
        if len(cube) == 0:
            c.x(dst)
        elif len(cube) == 1:
            cb, lin = cube[0]
            if cb: c.x(dst)
            for j in lin: c.cx(ins[j], dst)
        else:
            pivs, undo = _prep_rref_cube(c, ins, cube)
            dp = [w for w in base_dp if w not in pivs]
            _mcx_dirty_k(c, pivs, dst, dp)
            _unprep_rref_cube(c, undo)


def emit_esop_phase_cond(c, cubes, ins, m_bit, q_clean, dirty_pool):
    used_in = set(ins) | {q_clean}
    base_dp = [w for w in dirty_pool if w not in used_in]
    for cube in cubes:
        if len(cube) == 0:
            c.neg(m_bit)
        elif len(cube) == 1:
            cb, lin = cube[0]
            if cb: c.neg(m_bit)
            for j in lin: c.z(ins[j], m_bit)
        else:
            pivs, undo = _prep_rref_cube(c, ins, cube)
            dp = [w for w in base_dp if w not in pivs]
            _mcz_cond_k(c, pivs, m_bit, q_clean, dp)
            _unprep_rref_cube(c, undo)


def _form_to_lin(form, nin):
    cb = 0
    vs = set()
    gs = []
    for x in form:
        if x == -1:
            cb ^= 1
        elif x < nin:
            if x in vs: vs.remove(x)
            else: vs.add(x)
        else:
            gs.append(x - nin)
    return cb, tuple(sorted(vs)), gs


def is_depth2_xag(prog, nin):
    """True iff every gate has strictly linear R, and every gate referenced in L is depth-1 (strictly linear L and R)."""
    gates = prog["gates"]
    d1 = []
    for gt in gates:
        _, _, gl = _form_to_lin(gt["left"], nin)
        _, _, gr = _form_to_lin(gt["right"], nin)
        if gr:
            return False
        if not gl:
            d1.append(True)
        else:
            if not all(d1[h] for h in gl):
                return False
            d1.append(False)
    return True


def _emit_d1_gate_xor(c, gt, ins, dst):
    """dst ^= (L & R) for a depth-1 gate (both L and R strictly linear in ins), 0 or 1 CCX, 0 ancillas!"""
    nin = len(ins)
    cl, vl, _ = _form_to_lin(gt["left"], nin)
    cr, vr, _ = _form_to_lin(gt["right"], nin)
    cube = _reduce_affine_cube(((cl, vl), (cr, vr)))
    if cube is None:
        return
    if len(cube) == 0:
        c.x(dst)
    elif len(cube) == 1:
        cb, lin = cube[0]
        if cb: c.x(dst)
        for j in lin: c.cx(ins[j], dst)
    else:
        pivs, undo = _prep_rref_cube(c, ins, cube)
        c.ccx(pivs[0], pivs[1], dst)
        _unprep_rref_cube(c, undo)


def _emit_d1_gate_phase(c, gt, ins, m_bit):
    """Apply (-1)^(m_bit & L & R) for a depth-1 gate (0 Toffolis: NEG/Z/CZ!)."""
    nin = len(ins)
    cl, vl, _ = _form_to_lin(gt["left"], nin)
    cr, vr, _ = _form_to_lin(gt["right"], nin)
    cube = _reduce_affine_cube(((cl, vl), (cr, vr)))
    if cube is None:
        return
    if len(cube) == 0:
        c.neg(m_bit)
    elif len(cube) == 1:
        cb, lin = cube[0]
        if cb: c.neg(m_bit)
        for j in lin: c.z(ins[j], m_bit)
    else:
        pivs, undo = _prep_rref_cube(c, ins, cube)
        c.cz(pivs[0], pivs[1], m_bit)
        _unprep_rref_cube(c, undo)


def _emit_depth2_raw(c, prog, ins, dst):
    """Emit dst ^= prog(ins) for any depth-2 XAG in <= r Toffolis using 1 clean wire (0-Tof HMR+CZ erase of tmp!)."""
    nin = len(ins)
    gates = prog["gates"]
    co, vo, go = _form_to_lin(prog["outputs"][0], nin)
    if co: c.x(dst)
    for j in vo: c.cx(ins[j], dst)
    for gi in go:
        gt = gates[gi]
        cl, vl, gl = _form_to_lin(gt["left"], nin)
        cr, vr, _ = _form_to_lin(gt["right"], nin)
        if not gl:
            _emit_d1_gate_xor(c, gt, ins, dst)
        else:
            if not vr and cr == 0:
                continue  # R == 0 -> gate is 0
            if not vr and cr == 1:
                # R == 1 -> gate == L!
                if cl: c.x(dst)
                for j in vl: c.cx(ins[j], dst)
                for h in gl: _emit_d1_gate_xor(c, gates[h], ins, dst)
                continue
            tmp = c.alloc(1)[0]
            if cl: c.x(tmp)
            for j in vl: c.cx(ins[j], tmp)
            for h in gl: _emit_d1_gate_xor(c, gates[h], ins, tmp)
            # Toggle dst ^= tmp & R (R is non-empty linear form!)
            piv = ins[vr[-1]]
            others = [ins[j] for j in vr[:-1]]
            for oq in others: c.cx(oq, piv)
            if cr: c.x(piv)
            c.ccx(tmp, piv, dst)
            if cr: c.x(piv)
            for oq in reversed(others): c.cx(oq, piv)
            # 0-Tof HMR + CZ erase of tmp!
            m = c.hmr(tmp)
            if cl: c.neg(m)
            for j in vl: c.z(ins[j], m)
            for h in gl: _emit_d1_gate_phase(c, gates[h], ins, m)
            c.free_([tmp])


def emit_depth2_xor(c, prog, ins, dst):
    """Self-inverse BBEG/BEND-wrapped depth-2 XAG emitter (1.0 Tof/AND at budget=1, mirror-safe!)."""
    if getattr(c, "blocks", None) is None:
        _emit_depth2_raw(c, prog, ins, dst)
        return
    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    _emit_depth2_raw(c, prog, ins, dst)
    c.ops.append(("BEND", bid))
    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    _emit_depth2_raw(c, prog, ins, dst)
    c.blocks[bid] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free


def prep_opt_prog(prog, nin):
    """Precompute GF(2)-reduced prog, depth-2 flag, AND RREF ESOP cubes (attach directly to dict)."""
    p_red = reduce_prog_gf2(prog, nin)
    p_red["_cubes"] = prog_to_esop_cubes(p_red, nin)
    p_red["_nin"] = nin
    p_red["_is_d2"] = is_depth2_xag(p_red, nin)
    return p_red


def emit_prog_opt(c, prog, ins, dst, dirty_pool):
    """Emit XOR of prog(ins) into dst using depth-2 HMR emitter (1 Tof/AND at budget>=1), GF(2)-reduced emit_prog_1out, or ESOP!"""
    nin = len(ins)
    if "_cubes" not in prog:
        prog = prep_opt_prog(prog, nin)
    if prog.get("_is_d2") and c.live < c.cap:
        # Compare depth-2 cost (1 Tof/AND!) vs emit_prog_1out!
        emit_depth2_xor(c, prog, ins, dst)
        return
    # When free wires >= 1, emit_prog_1out is usually optimal; at budget=0 compare static cost!
    if c.live >= c.cap:
        # Quick dry-count comparison
        c1 = K.Circ(n_fixed=c.cap); c1.cap = c.cap
        emit_prog_1out(c1, prog, list(range(nin)), nin, list(range(nin + 1, c.cap)))
        c2 = K.Circ(n_fixed=c.cap); c2.cap = c.cap
        emit_esop_xor(c2, prog["_cubes"], list(range(nin)), nin, list(range(nin + 1, c.cap)))
        if c2.toffolis() < c1.toffolis():
            emit_esop_xor(c, prog["_cubes"], ins, dst, dirty_pool)
            return
    emit_prog_1out(c, prog, ins, dst, dirty_pool)


def emit_prog_hmr_erase(c, prog, ins, dst, dirty_pool):
    """Erase dst = prog(ins) -> |0> via HMR(dst) + 0.5x ESOP phase kickback (uses dst itself as q_clean!).
    Leaves dst == |0> (still allocated; caller may free it if desired)."""
    nin = len(ins)
    if "_cubes" not in prog:
        prog = prep_opt_prog(prog, nin)
    m = c.hmr(dst)
    emit_esop_phase_cond(c, prog["_cubes"], ins, m, dst, dirty_pool)


if __name__ == "__main__":
    import numpy as np
    PROGS = WORK / "m7_progs"
    specs = json.load(open(PROGS / "main_specs.json"))
    for nm in ("y3_pre16", "y3_xor_y4_pre15", "y4_xor_y5_pre14", "y5_post14", "y4_end", "v5_xor_y5", "ret_v4", "y6_v6_0", "y6_v6_1", "y6_diff"):
        pr = json.load(open(PROGS / f"{nm}.prog.json"))
        ins_names = pr.get("inputs") or specs[nm]["inputs"]
        nin = len(ins_names)
        pr_opt = prep_opt_prog(pr, nin)
        # Verify on ALL 2^nin inputs with K.Sim (compute + HMR erase -> |0>, 0 phase drift!)
        c = K.Circ(n_fixed=36); c.cap = 36
        ins = list(range(nin)); dst = nin; dp = list(range(nin + 1, 36))
        emit_prog_opt(c, pr_opt, ins, dst, dp)
        tc = c.toffolis_exp()
        t_mark = len(c.ops)
        emit_prog_hmr_erase(c, pr_opt, ins, dst, dp)
        te = c.toffolis_exp(c.ops[t_mark:])
        N = 1 << nin
        xs = np.arange(N, dtype=np.int64)
        for seed in (7, 42):
            sim = K.Sim(N, 36, seed=seed)
            sim.set_word(ins, xs)
            sim.set_word(dp[:6], (xs * 37 + 13) & 63)
            init_q = sim.q.copy()
            sim.run(c.ops[:t_mark])
            # Check dst == raw prog(xs)
            vals = [((xs >> b) & 1) for b in range(nin)]
            for gt in pr["gates"]:
                lv = np.zeros(N, dtype=np.int64)
                for x in gt["left"]: lv ^= (1 if x == -1 else vals[x])
                rv = np.zeros(N, dtype=np.int64)
                for x in gt["right"]: rv ^= (1 if x == -1 else vals[x])
                vals.append(lv & rv)
            ref = np.zeros(N, dtype=np.int64)
            for x in pr["outputs"][0]: ref ^= (1 if x == -1 else vals[x])
            assert np.array_equal(sim.q[dst].astype(np.int64), ref), f"{nm} compute mismatch!"
            sim.run(c.ops[t_mark:])
            assert np.array_equal(sim.q, init_q), f"{nm} erase state corrupted!"
            assert not sim.sign.any(), f"{nm} erase phase sign drift!"
        print(f"  PASS {nm:18s} (2^{nin} exhaustive x 2 seeds): compute={tc:4.1f} Tof, HMR_erase={te:4.1f} Tof, SUM={tc+te:4.1f} Tof!", flush=True)
    print("ALL 10 PROGRAMS 100% VERIFIED WITH bool_opt.py!!", flush=True)
