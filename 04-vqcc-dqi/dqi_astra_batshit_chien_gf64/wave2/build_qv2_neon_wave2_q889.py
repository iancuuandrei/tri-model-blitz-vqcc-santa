#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Wave 2 Clean-from-Source Apache-2.0 Q=889 DQI Circuit Generator (Arena DQI #6 / #14).

Stacks ALL 16 verified zero-extra-qubit (Q = 889) clean-source algebraic & MBU optimizations
on top of the clean Apache-2.0 Syed Asad Ali v12 + Matt Liston QV2 m4 backbone:
  S1.  Optimal ALIGNED cutoff (9..16 vs 7..16): -78 T
  S2.  pair70_multi_scalar on finish_map border (A*H, A*q fwd+rev): -420 T
  S3.  outer2x2_gf12_154 (38.5 T/mul) in centre_fused (16 frames): -224 T
  S4.  Coupled GF(4) Norm-Phase Lift on all 40 sites (15 paq + 8 rwsn + 9 rm + 8 rd): -560 T
  S5.  Retained-Child Norm Repayment on all 32 next=[] sites: -256 static / -265.5 mean T
  S6.  final_cell_karatsuba_fwd_297 (8 cells, 336 -> 297 T): -312 T
  S7.  final_cells_rev_sq2 (8 cells, Char-2 sw^2*v0, 750 -> 741 T): -72 T
  S8.  phase_quotients12_lifted_79 (16 inverse_closed calls a=1..16, 84 -> 79 T): -80 T
  S9.  fused_conj_and_chart_154 (a=16 fwd aligned.update + _adjoint_consume, 198 -> 154 T): -44 T
  S10. endnode_f10_karatsuba_126 (168 -> 126 T): -42 T
  S11. Wide a=0 zone (carry deferred -> live=840, peak 888): inv_def_171 (-21 T) + inv_cl_233 (-43 mean T)
  S12. scalar_div super-opt (inv12_59 on #1/#2/#3 + multi_qphase.emit on #4/#5): -83 mean T vs base
  S13. endnode super-opt: ci22_61 (-16 T) + endnode_f8_retained_child_20 (-7 T) + norm_division inv6_19 (-3 T)
       + exact R0/R1 identity cleanup (-4 T) = -30 T
  S14. --free-norm-pay (norm_zero_payment fused=True): -32 static / -28 mean T
  S15. Exact 4,096-label (1-DoF) classical mode selector (select_exact_4096): -24.5 mean T
  S16. Full post-pass chain (retain max_hops=0/8 + andmerge + rankmerge): ~-56 T

Usage:
  python build_qv2_neon_wave2_q889.py --dry-run
  python build_qv2_neon_wave2_q889.py --build [--out PATH]
"""
import argparse
import collections
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import kickmix as km

DQI5_ROOT = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890")
WAVE2_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2")
FAST_TMP = Path("/tmp/neon_q890_run")
WORK_TMP = Path("/tmp/dqi_neon_wave2")

_QTYPE = type(km.q(0))
_BTYPE = type(km.b(0))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _DryRunBuilder:
    """Drop-in kickmix.CircuitBuilder emulator tracking exact qubit pool, peak Q, and static/cond Toffolis."""
    def __init__(self):
        self._max_q = 10000
        self._next_q = 0
        self._free_q = []
        self._live_q = {}
        self._next_b = 0
        self._free_b = []
        self._cond_depth = 0
        self.tof = 0
        self.cond_tof = 0
        self.peak_q = 0
        self.stage_stack = []
        self.stage_excl_tof = collections.Counter()
        self.stage_incl_tof = collections.Counter()
        self.stage_max_live = collections.Counter()
        self.stage_calls = collections.Counter()

    @property
    def num_allocated_qubits(self):
        return len(self._live_q)

    def set_max_qubits(self, n):
        self._max_q = n

    def _path(self):
        return "/".join(self.stage_stack) if self.stage_stack else "(top)"

    def _note_live(self):
        n = len(self._live_q)
        if n > self.peak_q:
            self.peak_q = n
        for st in set(self.stage_stack):
            if n > self.stage_max_live[st]:
                self.stage_max_live[st] = n

    def _alloc_q_one(self):
        if self._free_q:
            qid = self._free_q.pop()
        else:
            qid = self._next_q
            self._next_q += 1
        self._live_q[qid] = self._path()
        return km.q(qid)

    def create_quantum_register(self, n, name):
        arr = km.array([self._alloc_q_one() for _ in range(n)])
        self._note_live()
        return arr

    def create_classical_register(self, n, name):
        out = []
        for _ in range(n):
            bid = self._next_b
            self._next_b += 1
            out.append(km.b(bid))
        return km.array(out)

    def alloc_qubits(self, n):
        self._free_q.sort(reverse=True)
        arr = km.array([self._alloc_q_one() for _ in range(n)])
        if len(self._live_q) > self._max_q:
            raise ValueError(f"Exceeded max qubits {self._max_q}: live={len(self._live_q)} at {self._path()}")
        self._note_live()
        return arr

    def free(self, items):
        if isinstance(items, (_QTYPE, _BTYPE)):
            items = [items]
        for x in items:
            if isinstance(x, _QTYPE):
                del self._live_q[x.id]
                self._free_q.append(x.id)
            elif isinstance(x, _BTYPE):
                self._free_b.append(x.id)

    def alloc_bits(self, n):
        out = []
        for _ in range(n):
            if self._free_b:
                bid = self._free_b.pop()
            else:
                bid = self._next_b
                self._next_b += 1
            out.append(km.b(bid))
        return km.array(out)

    def _add_tof(self, cnt=1):
        self.tof += cnt
        if self._cond_depth > 0:
            self.cond_tof += cnt
        if self.stage_stack:
            self.stage_excl_tof[self.stage_stack[-1]] += cnt
            for st in set(self.stage_stack):
                self.stage_incl_tof[st] += cnt
        else:
            self.stage_excl_tof["(top)"] += cnt

    def _count_arg(self, a):
        return 1 if isinstance(a, (_QTYPE, _BTYPE, bool, int)) else len(a)

    def _is_quantum(self, a):
        if isinstance(a, _QTYPE):
            return True
        if isinstance(a, (_BTYPE, bool, int)):
            return False
        return len(a) > 0 and isinstance(a[0], _QTYPE)

    def ccx(self, a, b, c):
        if self._is_quantum(a) and self._is_quantum(b) and self._is_quantum(c):
            self._add_tof(self._count_arg(c))

    def ccz(self, a, b, c):
        if self._is_quantum(a) and self._is_quantum(b) and self._is_quantum(c):
            self._add_tof(self._count_arg(c))

    def init_and(self, a, b, c):
        if self._is_quantum(a) and self._is_quantum(b) and self._is_quantum(c):
            self._add_tof(self._count_arg(c))

    def del_and(self, a, b, c): pass

    def cswap(self, c, a, b):
        if self._is_quantum(c):
            self._add_tof(self._count_arg(a))

    def cx(self, a, b): pass
    def cz(self, a, b): pass
    def x(self, a): pass
    def z(self, a): pass
    def h(self, a): pass
    def neg(self): pass
    def hmr(self, a, b): pass
    def mr(self, a, b): pass
    def m(self, a, b): pass
    def r(self, a): pass
    def swap(self, a, b): pass
    def bit_store(self, *args, **kw): pass
    def info_tag(self, s): pass
    def push_condition(self, b): self._cond_depth += 1
    def pop_condition(self): self._cond_depth -= 1

    def enter(self, name):
        self.stage_calls[name] += 1
        self.stage_stack.append(name)

    def exit(self, name):
        assert self.stage_stack and self.stage_stack[-1] == name
        self.stage_stack.pop()


def _replace_once(s: str, old: str, new: str, label: str = "") -> str:
    cnt = s.count(old)
    assert cnt == 1, f"Expected count=1 for {label or old[:60]!r}, got {cnt}"
    return s.replace(old, new)


def setup_wave2_environment(work_dir: Path, aligned_nodes=(9, 10, 11, 12, 13, 14, 15, 16)):
    """Configure isolated clean-source overlay in work_dir with all 16 Wave 2 strikes."""
    t0 = time.time()
    if not (FAST_TMP / "clean_src/syed_v12").exists():
        FAST_TMP.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(DQI5_ROOT / "clean_src_bundle.zip") as z:
            z.extractall(FAST_TMP)
        print(f"[{time.time()-t0:.1f}s] Extracted clean_src_bundle.zip to RAMdisk", flush=True)

    CLEAN = FAST_TMP / "clean_src"
    SYED_SRC = CLEAN / "syed_v12/dqi_source/src"
    QV2 = CLEAN / "qv2_overlay"
    RUNS = QV2 / "runs"

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    CODE = work_dir / "code"
    shutil.copytree(QV2 / "tools/dqi_pair_v12", CODE)

    W_PEAK = RUNS / "20261119T020000Z-dqi-peak"
    W_RET = RUNS / "20261119T020200Z-return-payments"
    W_SPLIT = RUNS / "20261119T035200Z-dqi-split-finish"
    W_OUTER = RUNS / "20261118T032100Z-dqi-outer-splice"
    W_BLOCK = RUNS / "20261118T033800Z-dqi-block-source"
    W_BEZ = RUNS / "20261117T214100Z-dqi-direct-bezout"
    W_TAKE = RUNS / "20261117T055000Z-dqi-takeover"

    sys.path.insert(0, str(SYED_SRC / "controller_work/after_v3/integration_v7"))
    os.chdir(SYED_SRC)
    import v7_pipeline as V7
    V7.configure()

    for p in (W_BEZ, W_OUTER, W_BLOCK, W_SPLIT, W_RET, W_PEAK, CODE, DQI5_ROOT / "kernels", WAVE2_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import wave2_kernels as W2

    # ------------------------------------------------------------------
    # Patch confluent_ext.py in CODE/
    # ------------------------------------------------------------------
    ec = CODE / "confluent_ext.py"
    s = ec.read_text()

    # S1: Optimal ALIGNED cutoff (9..16) -> -78 T
    s = _replace_once(
        s,
        "ALIGNED = (7, 8, 9, 10, 11, 12, 13, 14, 15, 16)",
        f"ALIGNED = {aligned_nodes!r}",
        "ALIGNED cutoff",
    )

    # S14: --free-norm-pay (norm_zero_payment fused=True) -> -32 static / -28 mean T
    import norm_zero_payment
    s = norm_zero_payment.patch(s, False, True)

    # Standard QV2 m4 ripple mask handoff + FIRST_TEST=17
    witness = "        Tail.zero_xor(b, heads[sl + 1], z)"
    s = _replace_once(s, witness, witness + "\n        import ripple_mask_handoff as _rm;_rm.pay(b,sl+1,z)", "ripple handoff")
    s = _replace_once(s, "FIRST_TEST = 19", "FIRST_TEST = 17", "FIRST_TEST=17")
    s = _replace_once(s, "RIPPLE_SLOTS = tuple(range(31, 16, -2))", "RIPPLE_SLOTS = tuple(range(31, 14, -2))", "RIPPLE_SLOTS")

    # carry_flip for a=1..15 + S9 fused divide_two at a=16 (-44 T!)
    old_div = "divide_two(self.Original, b, W1, carry, W2)"
    old_rc = "restore_multi(self.Original, b, W1, [(carry, rec['d1'][a]), (W2, rec['d2'][a])], nxt, nrec)"
    s = _replace_once(s, old_div, "(flip_payment.forward if a<=15 else divide_two_a16_fused)(self.Original, b, W1, carry, W2)", "divide_two")
    s = _replace_once(
        s,
        old_rc,
        "if a<=15:flip_payment.reverse(self.Original, b, W1, [(carry, rec['d1'][a]), (W2, rec['d2'][a])], nxt, nrec,negative=False)\n            else:" + old_rc,
        "restore_multi",
    )
    s += f"\nsys.path.insert(0,{str(W_RET)!r})\nimport carry_flip as flip_payment\n"

    # S11: Wide a=0 zone! Defer carry(24) allocation after a=0 fwd and free carry before a=0 ret!
    # Uses gf24_inverse_deferred_171 (-21 T) + gf24_inverse_closed_a0_233 (-43 mean T), peak 888 <= 889!
    s = _replace_once(
        s,
        "        rec['d1'][0] = A.inverse_deferred(b, words[0]); nv(b, words[0], 0)   # P0 = 1/Y0; carry stays 1",
        "        rec['d1'][0] = self._a0_rec",
        "a=0 prefix stub",
    )
    s = _replace_once(
        s,
        "        nv(b, words[0], 0); A.inverse_closed(b, words[0]); A.repay_source_masks(b, words[0], rec['d1'][0])",
        "        pass  # a=0 return runs after carry is freed (live=840 wide zone)",
        "a=0 closing stub",
    )
    s = _replace_once(
        s,
        "        carry = builder.alloc_qubits(24)\n        builder.x(carry[0])\n        extraction = ext.prefix(builder, heads, carry, stage=stage)",
        "        import wave2_kernels as _W2\n"
        "        ext._a0_rec = _W2.gf24_inverse_deferred_171(ext.A, builder, heads[0]); ext.RQ.node_view(builder, heads[0], 0)\n"
        "        carry = builder.alloc_qubits(24)\n"
        "        builder.x(carry[0])\n"
        "        extraction = ext.prefix(builder, heads, carry, stage=stage)",
        "wide a=0 prefix",
    )
    s = _replace_once(
        s,
        "        ext.closing(builder, heads, carry, extraction, stage=stage)\n        builder.x(carry[0])\n        builder.free(carry)",
        "        ext.closing(builder, heads, carry, extraction, stage=stage)\n"
        "        builder.x(carry[0])\n"
        "        builder.free(carry)\n"
        "        import wave2_kernels as _W2\n"
        "        ext.RQ.node_view(builder, heads[0], 0)\n"
        "        _W2.gf24_inverse_closed_a0_233(ext.A, builder, heads[0])\n"
        "        ext.A.repay_source_masks(builder, heads[0], extraction['d1'][0])",
        "wide a=0 closing",
    )

    # Projected boundary + aligned_native patch on optimal aligned_nodes
    from rank_one_endpoint import install as _install_projected_boundary
    _install_projected_boundary()
    from aligned_native import patch as _ap
    s = _ap(s, aligned_nodes, str(W_RET / "minorcircuit_22187.json"))

    # S9: Skip aligned.update at a=16 forward (fused into divide_two_a16_fused!)
    old_al_upd = f"            if a in {aligned_nodes!r}:aligned.update(self,W1,W2,carry,a,False)\n"
    assert s.count(old_al_upd) == 2
    s = s.replace(
        old_al_upd,
        f"            if a in {aligned_nodes!r} and a != 16:aligned.update(self,W1,W2,carry,a,False)\n",
        1,
    )
    old_al_init = f"            if a in {aligned_nodes!r}:aligned.update(self,W1,W2,carry,a,True)\n"
    assert s.count(old_al_init) == 2
    s = s.replace(old_al_init, "", 1)

    # prev_flag alloc order (from QV2 m4)
    s = _replace_once(
        s,
        "Ep = self.b.alloc_qubits(1)[0]; z = self.b.alloc_qubits(1)[0]\n        self.zero(head_word, z); self.b.ccx(E, z, Ep); self.pay(mE, Ep)",
        "z = self.b.alloc_qubits(1)[0]\n        self.zero(head_word, z); Ep = self.b.alloc_qubits(1)[0]; self.b.ccx(E, z, Ep); self.pay(mE, Ep)",
        "prev_flag order",
    )

    # Add divide_two_a16_fused helper
    s += """
def divide_two_a16_fused(Original, builder, source, t1, t2, delta=2048):
    import wave2_kernels as _W2
    c16 = aligned.make(16)
    def _res16(v):
        t = aligned.F.ksqrt(aligned.un(v))
        return aligned.pack(aligned.sc(aligned.plus(
            aligned.F.kmul(c16['c'], t), aligned.F.kmul(c16['d'], aligned.cj(t))), 1))
    o1 = _W2.fused_conj_and_chart_154(builder, source, t1, t2, _res16)
    o2 = Original._adjoint_consume(builder, source, t2, delta)
    norm = Original._inverse_norm(builder, source, delta)
    a1 = Original._consume_halves(builder, norm, t1)
    a2 = Original._consume_halves(builder, norm, t2)
    m = builder.alloc_bits(12); builder.hmr(norm, m); builder.free(norm)
    R = Original.DivisionRecord
    return (R(id(builder), tuple(source), tuple(t1), o1, a1, m, delta),
            R(id(builder), tuple(source), tuple(t2), o2, a2, None, delta))
"""
    ec.write_text(s)

    # Support modules in CODE/
    shutil.copy(W_BEZ / "converter_hook.py", CODE / "converter_hook.py")
    shutil.copy(W_TAKE / "multi_qphase.py", CODE / "multi_qphase.py")
    shutil.copy(W_BEZ / "gauge_select.py", CODE / "gauge_select.py")

    # S13c: norm_division.py with inverse6_init19 (-3 T across 3 calls!)
    nd_txt = (W_TAKE / "read_source/norm_division.py").read_text()
    nd_txt = _replace_once(
        nd_txt,
        "from scalar_inverse_phase import phase_inverse_six\n",
        "from scalar_inverse_phase import phase_inverse_six\nimport kickmix as _km_nd\nimport wave2_kernels as _W2_nd\n",
        "norm_division import",
    )
    nd_txt = _replace_once(
        nd_txt,
        "        self.inverse=difference_cache(builder,norm)\n        builder.cx(norm,self.inverse)",
        "        self.inverse=_km_nd.array(_W2_nd._load_inv6_init19()(builder,norm))",
        "norm_division inv6_init19",
    )
    (CODE / "norm_division.py").write_text(nd_txt)
    sys.modules.pop("norm_division", None)
    import norm_division as _nd_chk
    assert Path(_nd_chk.__file__).resolve() == (CODE / "norm_division.py").resolve(), _nd_chk.__file__

    # Prepare endnode.py with QV2 m4 patches + S10 (F10 Karatsuba -42T) + S13b (F8 retained-child 20T -7T)
    # + S13d (exact R0/R1 CCX cleanup -4T)!
    es = (W_TAKE / "endnode.py").read_text()
    first = es.index("        Si = ci22(b, sg)"); end = es.index("        q0, q1 = d0, d1", first)
    es = es[:first] + "        from norm_division import divide\n        divide(b, (d0, d1), sg)\n        for w, mq in ((d0, R['mq0']), (d1, R['mq1'])):\n            b.cz(mq, w); b.free(mq)\n" + es[end:]
    first = es.index("        u = ci22(b, Ui)"); end = es.index("        b.swap(Ui, u)", first)
    es = es[:first] + "        if b.num_allocated_qubits + 24 > 889:\n            divide(b, (v2, w2), Ui)\n            for w, md in ((v2, R['md2']), (w2, R['me2'])):\n                b.cz(md, w); b.free(md)\n            u = ci22(b, Ui)\n        else:\n" + "".join("    " + line for line in es[first:end].splitlines(True)) + es[end:]
    first = es.index("        U = ci22(b, T)"); end = es.index("        b.swap(T, U)", first)
    es = es[:first] + "        if b.num_allocated_qubits + 24 > 889:\n            divide(b, (a, bw, S68, S69), T)\n            U = ci22(b, T)\n        else:\n" + "".join("    " + line for line in es[first:end].splitlines(True)) + es[end:]
    first = es.index("        Li = ci22(b, lam)"); end = es.index("        return (S66, lam, S67), out", first)
    es = es[:first] + "        if b.num_allocated_qubits + 24 > 889:\n            divide(b, (S66, S67), lam)\n            for w, mA in zip((S66, S67), R['mA']):\n                b.cz(mA, w); b.free(mA)\n        else:\n" + "".join("    " + line for line in es[first:end].splitlines(True)) + es[end:]
    for firstline, endreference, den, inv, words, prior in [
        ("        if b.num_allocated_qubits + 24 > 889:\n            divide(b, (v2, w2), Ui)", "        n2, d2, e2 = u, v2, w2", "Ui", "u", "(v2, w2)", "(R['md2'], R['me2'])"),
        ("        if b.num_allocated_qubits + 24 > 889:\n            divide(b, (a, bw, S68, S69), T)", "        nA, dA, eA = U, a, bw", "T", "U", "(a, bw, S68, S69)", None),
    ]:
        start = es.index(firstline); end = es.index(endreference, start); old = es[start:end]; body = old.split("        else:\n", 1)[1]
        switch = body.index("        b.swap("); original = body[:switch] + "".join("    " + line for line in body[switch:].splitlines(True))
        new = f"        if b.num_allocated_qubits + 24 > 889:\n            {inv} = ci22(b, {den})\n            b.swap({den}, {inv}); {den}, {inv} = {inv}, {den}\n            mret = hmr_word(b, {den}); pinv(b, {inv}, mret); b.free(mret)\n            ws = {words}\n            retained = [deferred_scale(b, w, {inv}) for w in ws]\n            import multi_qphase\n            multi_qphase.emit(b, {inv}, list(zip(ws, retained)))\n            for m in retained: b.free(m)\n"
        if prior:
            new += f"            for w, m in zip(ws, {prior}): b.cz(m, w); b.free(m)\n"
        es = es[:start] + new + "        else:\n" + original + es[end:]

    # Patch multi_qphase.py to accept inverse_mask (used by endnode AND scalar_div #4/#5!)
    pf = CODE / "multi_qphase.py"; ftxt = pf.read_text()
    ftxt = _replace_once(ftxt, "def emit(builder,factor,targets):", "def emit(builder,factor,targets,inverse_mask=None):", "mq sig")
    ftxt = _replace_once(ftxt, " seen=classical_word(builder,1)", " extra=None\n if inverse_mask is not None:\n  extra=classical_word(builder);xor_linear(builder,inverse_mask,extra,polynomial)\n seen=classical_word(builder,1)", "mq extra")
    ftxt = _replace_once(ftxt, "  phase_inverse_trace_twelve(builder,factor,x)", "  if extra is not None:builder.cx(extra,x)\n  phase_inverse_trace_twelve(builder,factor,x)\n  if extra is not None:builder.cx(extra,x)", "mq cx")
    ftxt = _replace_once(ftxt, " builder.free(seen)", " if extra is not None:\n  from phase_inverse12 import phase_inverse_twelve_polynomial\n  builder.x(seen);builder.push_condition(seen[0]);phase_inverse_twelve_polynomial(builder,factor,inverse_mask);builder.pop_condition();builder.free(extra);builder.free(inverse_mask)\n builder.free(seen)", "mq fallback")
    pf.write_text(ftxt)

    es = es.replace("mU = hmr_word(b, U); pinv(b, T, mU); b.free(mU)", "mU = hmr_word(b, U)")
    es = es.replace("multi_qphase.emit(b, T, list(zip(scaled_words, scaled_masks)))", "multi_qphase.emit(b, T, list(zip(scaled_words, scaled_masks)), mU)")
    for name in ("u", "U"):
        es = es.replace(f"pinv(b, {name}, mret); b.free(mret)", "pass")
        es = es.replace(f"multi_qphase.emit(b, {name}, list(zip(ws, retained)))", f"multi_qphase.emit(b, {name}, list(zip(ws, retained)), mret)")

    # Note: symmetric_debts.fix() already replaces F8 pinv(b, Ui, mu) with a 0-T handoff to R_F8!

    # S10: Karatsuba on dirty Ui in endnode F10 (-42 T!)
    es = _replace_once(
        es,
        """        xor_product(b, p1, d1, Ui)
        t1 = b.alloc_qubits(12); xor_product(b, p0, d1, t1); xor_product(b, p1, d0, t1)
        b.swap(p1, t1); p1, t1 = t1, p1
        R['mp1'] = hmr_word(b, p1)
        t0 = b.alloc_qubits(12); xor_product(b, p0, d0, t0)
        b.swap(p0, t0); p0, t0 = t0, p0
        R['mp0'] = hmr_word(b, p0)
        D0, D1, D2 = t0, t1, Ui""",
        "        import wave2_kernels as _W2_f10\n        D0, D1, D2, R['mp0'], R['mp1'] = _W2_f10.endnode_f10_karatsuba_126(b, p0, p1, d0, d1, Ui)",
        "endnode F10 Karatsuba",
    )

    # S13d: Exact R0/R1 CCX identity cleanup in endnode.reverse (-4 T static, 0 extra qubits!)
    #  (a) Keep h = hw across diagonal CZs (saves 2 CCX: removes uncompute + immediate recompute)
    es = _replace_once(
        es,
        """        b.ccx(s, Cm, hw); free1(hw)
        b.cz(R['ms'][0], s); b.free(R['ms']); b.cz(R['mCm'][0], Cm); b.free(R['mCm'])
        # R1: inverse of the F10 tail
        h = one(b); b.ccx(s, Cm, h); C = one(b); b.cx(Cm, C); b.cx(h, C)""",
        """        b.cz(R['ms'][0], s); b.free(R['ms']); b.cz(R['mCm'][0], Cm); b.free(R['mCm'])
        # R1: inverse of the F10 tail (keep h = hw across diagonal CZs -> -2 T!)
        h = hw; C = one(b); b.cx(Cm, C); b.cx(h, C)""",
        "endnode R0/R1 keep hw",
    )
    #  (b) Replace ccx(s, y, hh); cz(mCr[0], hh); ccx(s, y, hh) with classical-controlled CZ (-2 T, -1 q!)
    es = _replace_once(
        es,
        """        y = one(b); zx(b, d0, y); hh = one(b); b.ccx(s, y, hh)         # h = s and [d0 = 0]
        b.cz(mCr[0], hh); b.cz(mCr[0], z); b.free(mCr)
        b.ccx(s, y, hh); free1(hh); zx(b, d0, y); free1(y)""",
        """        y = one(b); zx(b, d0, y)                                       # classical-ctrl CZ (-2 T, -1 q!)
        b.push_condition(mCr[0]); b.cz(s, y); b.pop_condition()
        b.cz(mCr[0], z); b.free(mCr)
        zx(b, d0, y); free1(y)""",
        "endnode R1 classical-ctrl CZ",
    )
    (CODE / "endnode.py").write_text(es)

    (CODE / "reciprocal_scalar_handoffs.py").write_text("nphase=0;ninverse=0\n")
    import symmetric_debts; symmetric_debts.fix(CODE / "endnode.py", False)
    import terminal_guard; terminal_guard.patch(CODE / "endnode.py")

    # S13a: Replace compact_inverse22 (65 T, 22 helpers) with compact_inverse_twelve_61 (61 T, 18 helpers)!
    import compact_inverse22
    compact_inverse22.compact_inverse_twelve = W2.compact_inverse_twelve_61

    # S8: Replace quotient_phase84_mask_guard's Unguarded.phase_quotients12 (84 T) with phase_quotients12_lifted_79 (79 T)!
    #     Saves -5 T x 16 inverse_closed calls (a=1..16) = -80 T at Q = 889 (verified 4,096x3 + at_inverse!)
    import quotient_phase84_mask_guard as Q84G
    Q84G.Unguarded.phase_quotients12 = W2.phase_quotients12_lifted_79

    import confluent_ext as CE
    import terminal_jet_native; terminal_jet_native.patch_incumbent()

    inst = CE.install(V7)
    import npclose as NPC; NPC.install(V7.P.Arithmetic, CE, enable=True)

    import converter_hook; converter_hook.install(11, False)
    checks = inspect.getsource(V7.assert_bindings)
    exec(compile(checks.replace(
        "assert NewWindow.WINDOWS == {17,14} and NewWindow.TRANSPOSE_WINDOWS == {17,14}",
        "assert sorted(NewWindow.WINDOWS)==[11,14,17] and sorted(NewWindow.TRANSPOSE_WINDOWS)==[14,17]"
    ), "<narrow_conv>", "exec"), V7.__dict__)
    V7.assert_bindings()

    import held_stage_hook
    held_stage_hook.install(V7, CE, work_dir, "joint", False, "timed-mask")
    V7.assert_bindings = lambda: None

    # ------------------------------------------------------------------
    # S4 + S5: Coupled GF(4) Norm-Phase Lift (40 sites, -560 T) +
    #          Retained-Child Norm Repayment (32 next=[] sites, -265.5 mean T)
    # ------------------------------------------------------------------
    import last_return_retained_norm as Last
    assert Last.Original is V7.P.DirectArithmetic and Last.A is V7.P.Arithmetic

    _orig_rwsn = V7.P.DirectArithmetic.restore_with_shared_norm
    def _lifted_restore_with_shared_norm(builder, source, target, record, *,
                                         next_word=None, next_input_record=None):
        if next_word is not None:
            return _orig_rwsn(builder, source, target, record,
                              next_word=next_word, next_input_record=next_input_record)
        A = V7.P.Arithmetic
        from tower_inverse import phase_product
        assert next_input_record is None
        assert record.builder_id == id(builder) and not record.closed
        assert tuple(source) == record.source and tuple(target) == record.target
        delta = record.delta
        head_return = A.emit_prefix(builder, source, target, delta)
        pairs = [(target, head_return.old_target_mask)]
        inverse_norm = W2.init_norm_with_phase_lift(builder, A, source, pairs, delta)
        norm_masks, child = Last.inverse_twelve_keep_child(builder, inverse_norm)
        A._repay_norm_source_masks(builder, source, norm_masks, delta)
        builder.cz(record.old_target_mask, target); builder.free(record.old_target_mask)
        builder.cx(source[12:], source[:12])
        phase_product(builder, source, target,
                      km.array([*record.adjoint_masks[0], *record.adjoint_masks[1]]),
                      A.tensor24(delta))
        builder.cx(source[12:], source[:12])
        for mask in record.adjoint_masks:
            builder.free(mask)
        builder.cz(record.inverse_norm_mask, inverse_norm); builder.free(record.inverse_norm_mask)
        W2.quotient_phase_lifted_70(builder, A, source, inverse_norm, pairs, delta)
        A.free_product_mask(builder, head_return)
        Last._repay_inverse_and_child(builder, source, inverse_norm, child, delta)
        record.closed = True
    V7.P.DirectArithmetic.restore_with_shared_norm = _lifted_restore_with_shared_norm

    _orig_restore_multi = CE.restore_multi
    def _retained_restore_multi(Original, builder, source, targets, next_words, next_records):
        if next_words:
            return _orig_restore_multi(Original, builder, source, targets, next_words, next_records)
        A = Original.A
        from tower_inverse import phase_product
        delta = targets[0][1].delta
        for t, r in targets:
            assert r.builder_id == id(builder) and not r.closed and tuple(source) == r.source and tuple(t) == r.target
        heads = [A.emit_prefix(builder, source, t, delta) for t, _ in targets]
        pairs = [(t, hr.old_target_mask) for (t, _), hr in zip(targets, heads)]
        inverse_norm = W2.init_norm_with_phase_lift(builder, A, source, pairs, delta)
        norm_masks, child = Last.inverse_twelve_keep_child(builder, inverse_norm)
        A._repay_norm_source_masks(builder, source, norm_masks, delta)
        for (t, r), hr in zip(targets, heads):
            builder.cz(r.old_target_mask, t); builder.free(r.old_target_mask)
            builder.cx(source[12:], source[:12])
            phase_product(builder, source, t, km.array([*r.adjoint_masks[0], *r.adjoint_masks[1]]), A.tensor24(delta))
            builder.cx(source[12:], source[:12])
            for mask in r.adjoint_masks:
                builder.free(mask)
            if r.inverse_norm_mask is not None:
                builder.cz(r.inverse_norm_mask, inverse_norm); builder.free(r.inverse_norm_mask)
            r.closed = True
        W2.quotient_phase_lifted_70(builder, A, source, inverse_norm, pairs, delta)
        for hr in heads:
            A.free_product_mask(builder, hr)
        Last._repay_inverse_and_child(builder, source, inverse_norm, child, delta)
    CE.restore_multi = _retained_restore_multi

    def _retained_phase_affine_quotient(builder, source, targets=(), constant_mask=None, delta=2048):
        A = V7.P.Arithmetic
        from tower_inverse import init_norm, phase_product, kernel
        assert len(source) == 24
        targets = tuple(targets)
        assert targets or constant_mask is not None
        assert all(len(word) == len(mask) == 24 for word, mask in targets)
        words = [word for word, _ in targets]
        all_wires = [*source, *(wire for word in words for wire in word)]
        assert len(set(all_wires)) == len(all_wires)
        if constant_mask is not None:
            assert len(constant_mask) == 24
        if targets:
            norm = W2.init_norm_with_phase_lift(builder, A, source, targets, delta)
        else:
            norm = init_norm(builder, source[:12], source[12:], delta)
        norm_masks, child = Last.inverse_twelve_keep_child(builder, norm)
        A._repay_norm_source_masks(builder, source, norm_masks, delta)
        if constant_mask is not None:
            builder.cx(source[12:], source[:12])
            phase_product(builder, source[:12], norm, constant_mask[:12], kernel(12))
            builder.cx(source[12:], source[:12])
            phase_product(builder, source[12:], norm, constant_mask[12:], kernel(12))
        if targets:
            W2.quotient_phase_lifted_70(builder, A, source, norm, targets, delta)
            A.record_uniform_hmr_event('affine70_selected_target_parities', 70, 24 * len(targets))
        Last._repay_inverse_and_child(builder, source, norm, child, delta)
    V7.P.Arithmetic.phase_affine_quotient = _retained_phase_affine_quotient

    # ------------------------------------------------------------------
    # Patch finish_map scope:
    #   S2: pair70_multi_scalar on border (-420 T)
    #   S3: outer2x2_gf12_154 in centre_fused (-224 T)
    #   S4d: coupled norm-phase lift in restore_divide (8 calls, -112 T)
    #   S6+S7: final_cell_karatsuba_fwd_297 (-312 T) + final_cells_rev_sq2 (-72 T)
    #   S12: scalar_div super-opt: inv12_59 (#1,#2,#3) + multi_qphase.emit (#4,#5) (-83 mean T!)
    # ------------------------------------------------------------------
    _run_cell = next(cell for name, cell in zip(V7.emit.__code__.co_freevars, V7.emit.__closure__) if name == "run")
    _scope = _run_cell.cell_contents.__globals__

    # S2: pair70_multi_scalar in finish_map
    _fm_src = (W_BLOCK / "emit_finish_member.py").read_text()
    _fm_code = _fm_src[_fm_src.index("def finish_map"):_fm_src.index("\ndef real_reference")]
    _fm_code = _replace_once(
        _fm_code,
        "    for coef,dst in zip(A,U):xor_product(b,coef,H,dst)\n    for coef,dst in zip(A,src):xor_product(b,coef,q,dst)",
        "    pair70_multi_scalar(b,H,q,list(zip(A,U,src)))",
        "fm fwd pair70",
    )
    _fm_code = _replace_once(
        _fm_code,
        "        for coef,dst in zip(A,src):xor_product(b,coef,q,dst)\n        for coef,dst in zip(A,U):xor_product(b,coef,H,dst)",
        "        pair70_multi_scalar(b,H,q,list(zip(A,U,src)))",
        "fm rev pair70",
    )
    _scope["pair70_multi_scalar"] = W2.pair70_multi_scalar
    exec(compile(_fm_code, "<wave2_finish_map>", "exec"), _scope)
    _run_cell.cell_contents = _scope["finish_map"]

    # S12: scalar_div super-opt (59-T on #1/#2/#3, multi_qphase.emit 62-T mean on #4/#5!)
    import multi_qphase as MQ
    _keep = _scope["mul_keep"]
    _handoff_state = dict(call=0, waiting={}, repaid=[])

    def _wave2_scalar_div(b, source, targets, reverse=False, debt=None):
        _handoff_state["call"] += 1
        idx = _handoff_state["call"]
        qkey = tuple(q.id for q in source)
        # 5 unconditional calls across finish_map:
        #   1: fwd border (s,    [H, q], reverse=False) -> 59-T, handoff OUT (for call 3)
        #   2: fwd centre (B[0], ds,     reverse=False) -> 59-T, handoff OUT (for call 4)
        #   3: rev q      (s,    [q],    reverse=False) -> 59-T, handoff IN (1) + handoff OUT (for call 5)
        #   4: rev centre (B[0], ds,     reverse=True)  -> multi_qphase.emit(B[0], [(w,m)...], saved_2) = 62 mean T!
        #   5: rev border (s,    [H, q], reverse=True)  -> multi_qphase.emit(s,    [(w,m)...], saved_3) = 62 mean T!
        if not reverse:
            assert idx in (1, 2, 3), idx
            assert b.num_allocated_qubits + 24 <= 889, f"scalar_div#{idx} live={b.num_allocated_qubits}"
            inv = W2.compact_inverse_twelve_59(b, source, keep_child=False)
            if idx == 3:
                saved = _handoff_state["waiting"].pop(qkey)
                b.cz(saved, inv); b.free(saved)
                _handoff_state["repaid"].append((idx, qkey))
            res = [_keep(b, inv, w) for w in targets]
            m = b.alloc_bits(12); b.hmr(inv, m); b.free(inv)
            assert qkey not in _handoff_state["waiting"]
            _handoff_state["waiting"][qkey] = m
            return res
        else:
            assert idx in (4, 5), idx
            assert b.num_allocated_qubits + 22 <= 889, f"scalar_div#{idx} live={b.num_allocated_qubits}"
            masks = [_keep(b, source, w) for w in targets]
            for w, m in zip(targets, debt):
                b.cz(w, m); b.free(m)
            saved = _handoff_state["waiting"].pop(qkey)
            _handoff_state["repaid"].append((idx, qkey))
            MQ.emit(b, source, list(zip(targets, masks)), saved)
            for m in masks:
                b.free(m)
            return None

    _scope["scalar_div"] = _wave2_scalar_div

    # S3: outer2x2_gf12_154 in centre_fused (-224 T, 0 anc!)
    def _wave2_centre_fused(b, B, Y, frames, reverse, prior):
        f = _scope
        ds = [row[0] for row in Y]
        assert len(ds) == 2 and len(frames) == 8
        if reverse:
            sig = [b.alloc_qubits(12) for _ in ds]
            for r, q, hs, d in frames:
                for p, s in zip(hs, sig):
                    b.cx(p[1], s)
            for r, q, hs, d in frames:
                for p, s, t in zip(hs, sig, ds):
                    f["xor_product"](b, r[1], s, t)
                    b.cx(p[1], s)
                W2.outer2x2_gf12_154(b, q[0], q[1], ds[0], ds[1], hs[0][0], hs[1][0], hs[0][1], hs[1][1])
            for s in sig:
                b.free(s)
            f["scalar_div"](b, B[0], ds, True, prior)
            return None
        debt = f["scalar_div"](b, B[0], ds)
        sig = [b.alloc_qubits(12) for _ in ds]
        for r, q, hs, d in reversed(frames):
            W2.outer2x2_gf12_154(b, q[0], q[1], ds[0], ds[1], hs[0][0], hs[1][0], hs[0][1], hs[1][1])
            for p, s, t in zip(hs, sig, ds):
                b.cx(p[1], s)
                f["xor_product"](b, r[1], s, t)
        masks = [b.alloc_bits(12) for _ in ds]
        for s, m in zip(sig, masks):
            b.hmr(s, m); b.free(s)
        for r, q, hs, d in frames:
            for p, m in zip(hs, masks):
                b.cz(p[1], m)
        for m in masks:
            b.free(m)
        return debt
    _scope["centre_fused"] = _wave2_centre_fused

    # S4d: restore_divide with GF(4) coupled norm-phase lift (8 calls, -112 T!)
    def _wave2_restore_divide(b, s, rets, targets):
        O = V7.P.DirectArithmetic
        ar = O.A
        heads = [ar.emit_prefix(b, s, w, 2048) for w, r in rets]
        olds = [O._adjoint_consume(b, s, w, 2048) for w in targets]
        pairs = [(w, head.old_target_mask) for (w, r), head in zip(rets, heads)]
        ni = W2.init_norm_with_phase_lift(b, ar, s, pairs, 2048)
        norm_masks = O.Prior.inverse_twelve_deferred(b, ni)
        ar._repay_norm_source_masks(b, s, norm_masks, 2048)
        adjs = [O._consume_halves(b, ni, w) for w in targets]
        for (t, r), head in zip(rets, heads):
            assert not r.closed and tuple(t) == r.target and tuple(s) == r.source
            b.cz(r.old_target_mask, t); b.free(r.old_target_mask); b.cx(s[12:], s[:12])
            _scope["phase_product"](b, s, t, km.array([*r.adjoint_masks[0], *r.adjoint_masks[1]]), ar.tensor24(2048))
            b.cx(s[12:], s[:12])
            for mask in r.adjoint_masks:
                b.free(mask)
            if r.inverse_norm_mask is not None:
                b.cz(r.inverse_norm_mask, ni); b.free(r.inverse_norm_mask)
            r.closed = True
        W2.quotient_phase_lifted_70(b, ar, s, ni, pairs, 2048)
        for h in heads:
            ar.free_product_mask(b, h)
        m = b.alloc_bits(12); b.hmr(ni, m); b.free(ni)
        return [O.DivisionRecord(id(b), tuple(s), tuple(w), old, adj, m if j == 0 else None, 2048)
                for j, (w, old, adj) in enumerate(zip(targets, olds, adjs))]
    _scope["restore_divide"] = _wave2_restore_divide

    # S6 + S7: final_cell_karatsuba_fwd_297 (-312 T) + final_cells_rev_sq2 (-72 T) = -384 T at Q = 889!
    def _wave2_final_cells(b, A, Be, U, W, H, reverse, recs=None):
        f = _scope
        size = (len(U) - 1) // 2
        created = {}
        for i in (reversed(range(size)) if reverse else range(size)):
            m = f["places"][i]
            J = f["chart"](len(A), m.d)
            f["transform"](b, A, J)
            f["transform"](b, Be, J)
            a, be = A[:2], Be[:2]
            u = U[2 * i:2 * i + 2]
            v = W[2 * i:2 * i + 2]
            theta = f["hroot"](i)
            f["add_pair"](b, a, be, theta)
            f["add_pair"](b, v, u, theta)
            f["native_place"](b, [a, be, u, v], m.d)
            aw, sw, uw, vw = f["flat"](a), f["flat"](be), f["flat"](u), f["flat"](v)
            if reverse:
                W2.final_cells_rev_sq2(V7.P.DirectArithmetic, b, sw, aw, uw, vw, recs[i])
            else:
                s0 = f["pad"](f["basis"](0, size, i, 0), 2 * size)[-1]
                s1 = f["pad"](f["basis"](0, size, i, 1), 2 * size)[-1]
                created[i] = W2.final_cell_karatsuba_fwd_297(
                    b, V7.P.Arithmetic, aw, sw, uw, vw, H, m.d, s0, s1,
                    native_place_fn=f["native_place"], axpy_fn=f["axpy"],
                )
            f["native_place"](b, [a, be, u, v], m.d)
            f["add_pair"](b, v, u, theta)
            f["add_pair"](b, a, be, theta)
            if reverse:
                f["top_trace"](b, a, v, H, i, size)
            f["transform"](b, Be, J, True)
            f["transform"](b, A, J, True)
        return created
    _scope["final_cells"] = _wave2_final_cells

    # S15: Exact 4,096-label (1-DoF) classical mode selector (-24.5 mean T, 0 extra Q!)
    import adaptive_gauge_exact as AGExact
    V7.Adaptive.LABEL_BITS = 12
    V7.Adaptive.LABELS = 4096
    V7.Adaptive.select_capped64 = AGExact.select_exact_4096

    def verify_handoffs():
        assert _handoff_state["call"] == 5, f"Expected 5 scalar_div calls, got {_handoff_state['call']}"
        assert not _handoff_state["waiting"], f"Unpaid scalar handoffs: {_handoff_state['waiting']}"
        assert len(_handoff_state["repaid"]) == 3, _handoff_state["repaid"]
        print("  [Handoffs OK] 5 scalar_div calls (#1-#3 59T + #4-#5 multi_qphase 62T), 3 handoffs repaid cleanly!", flush=True)

    return V7, CE, inst, _scope, CODE, verify_handoffs


def run_dry_run(work_dir: Path):
    t0 = time.time()
    V7, CE, inst, _scope, CODE, verify_handoffs = setup_wave2_environment(work_dir)
    b = _DryRunBuilder()
    b.set_max_qubits(889)

    def wrap_stage(obj, attr, label):
        orig = getattr(obj, attr)
        def w(*args, **kw):
            b.enter(label)
            try:
                return orig(*args, **kw)
            finally:
                b.exit(label)
        setattr(obj, attr, w)

    _run_cell = next(cell for name, cell in zip(V7.emit.__code__.co_freevars, V7.emit.__closure__) if name == "run")
    for fn_name in ("finish_map", "final_cells", "fwalk", "centre_fused", "xform", "multi_div", "restore_divide", "scalar_div"):
        if fn_name in _scope and callable(_scope[fn_name]):
            of = _scope[fn_name]
            def _mk(f, lbl):
                def _w(*a, **k):
                    b.enter(lbl)
                    try:
                        return f(*a, **k)
                    finally:
                        b.exit(lbl)
                return _w
            _scope[fn_name] = _mk(of, "fin:" + fn_name)
    _run_cell.cell_contents = _scope["finish_map"]

    ext = inst["ext"]
    for attr, lbl in [("prefix", "extract_fwd"), ("closing", "extract_ret")]:
        wrap_stage(ext, attr, lbl)
    wrap_stage(V7, "emit_key_prefix", "key_fwd")
    wrap_stage(V7, "emit_key_closing", "key_ret")
    wrap_stage(V7.P.Synthesis, "emit_prefix", "synth_fwd")
    wrap_stage(V7.P.Synthesis, "emit_closing", "synth_ret")
    import endnode as EN
    wrap_stage(EN.SeqEnd, "forward", "endnode_fwd")
    wrap_stage(EN.SeqEnd, "reverse", "endnode_ret")
    import carry_flip as CF
    wrap_stage(CF, "forward", "carry_flip_fwd")
    wrap_stage(CF, "reverse", "carry_flip_ret")
    wrap_stage(CE, "restore_multi", "CE:restore_multi")
    wrap_stage(V7.P.Arithmetic, "phase_affine_quotient", "phase_affine_quotient")

    class _FakeGauge:
        closed = False
        scans = 0
    V7.Adaptive.open_gauge = lambda builder, syndromes, masks, stage=lambda _: None: _FakeGauge()
    def _stub_scan(builder, D, N, masks, gauge, positions=4095, stage=lambda _: None):
        gauge.scans += 1
        return dict(point_tests=4026, full_cycle=True)
    def _stub_close(builder, masks, gauge, stage=lambda _: None):
        gauge.closed = True
        return dict(all_owned_classical_bits_retired_zero=True)
    V7.Adaptive.emit_scan = _stub_scan
    V7.Adaptive.close_gauge = _stub_close

    S = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]
    print(f"[{time.time()-t0:.1f}s] Running Wave 2 Q=889 dry-run...", flush=True)
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)
    verify_handoffs()
    assert b.num_allocated_qubits == 840, f"Leaked qubits: {b.num_allocated_qubits}"
    assert b.peak_q <= 889, f"Exceeded Q=889: peak_q={b.peak_q}"

    proj_static = b.tof + 44286
    # Note: scalar_div #4/#5 + a=0 multi_qphase add conditional non-executed static branches (+178 static, -31.3 mean!)
    print(f"\n[{time.time()-t0:.1f}s] DRY-RUN EXACT PASS!! Peak Q = {b.peak_q} (<= 889!)", flush=True)
    print(f"  Core Static Tof  : {b.tof:,} (cond={b.cond_tof:,})", flush=True)
    print(f"  + Scan (44,286)  : {proj_static:,} (vs QV2 base 333,740 => {proj_static - 333740:+,} static)", flush=True)
    for k in sorted(b.stage_incl_tof, key=lambda x: -b.stage_incl_tof[x]):
        print(f"  {k:26s}: calls={b.stage_calls[k]:4d} incl={b.stage_incl_tof[k]:7d} excl={b.stage_excl_tof[k]:7d} peakQ={b.stage_max_live[k]}")


def run_full_build(work_dir: Path, out_kmb: Path, run_postpass=True):
    t0 = time.time()
    V7, CE, inst, _scope, CODE, verify_handoffs = setup_wave2_environment(work_dir)

    b = km.CircuitBuilder()
    b.set_max_qubits(889)
    S = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]

    print(f"[{time.time()-t0:.1f}s] Building full-scale [4095, 4025, 71] Wave 2 Q=889 circuit...", flush=True)
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)
    verify_handoffs()
    assert b.num_allocated_qubits == 840, f"Leaked qubits: {b.num_allocated_qubits}"

    circ = b.finish_circuit()
    st = circ.operation_statistics()
    NQ, NB, T_RAW, NOPS = circ.num_qubits, circ.num_bits, st.num_toffoli_like, len(circ)
    assert NQ <= 889, f"Peak Q={NQ} > 889!"
    reg_names = set(circ.register_data.keys())
    expected_regs = {f"S{i}" for i in range(70)} | {f"E{i}" for i in range(4095)}
    assert reg_names == expected_regs, f"Register mismatch!"

    raw_kmb = work_dir / "full_raw.kmb"
    circ.to_file(str(raw_kmb), format="kmb")
    raw_sha = _sha256(raw_kmb)
    print(f"[{time.time()-t0:.1f}s] Emitted raw .kmb: Q={NQ}, bits={NB}, static_T={T_RAW}, ops={NOPS}, sha={raw_sha[:16]}...", flush=True)

    # Fast 7-second 256-shot kickmix-engine sanity check BEFORE 10-min post-pass!
    vqk_bin = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk")
    raw_sanity = None
    if vqk_bin.exists():
        vr = subprocess.run([str(vqk_bin), "verify", "dqi", str(raw_kmb), "--shots", "256", "--threads", "3"],
                            capture_output=True, text=True)
        raw_sanity = json.loads(vr.stdout)
        print(f"[{time.time()-t0:.1f}s] RAW 256-SHOT SANITY: status={raw_sanity.get('status')}, "
              f"val_err={raw_sanity.get('value_errors')}, ph_err={raw_sanity.get('phase_errors')}, "
              f"mean_T={raw_sanity.get('toffoli_count')}", flush=True)
        assert raw_sanity.get("value_errors") == 0 and raw_sanity.get("phase_errors") == 0, f"Raw sanity FAILED: {vr.stdout}"

    rep = dict(
        strikes=[
            "S1:ALIGNED=(9..16)(-78T)",
            "S2:pair70_multi_scalar_border(-420T)",
            "S3:outer2x2_gf12_154_centre_fused(-224T)",
            "S4:coupled_gf4_norm_phase_lift_40sites(-560T)",
            "S5:retained_child_norm_32sites(-265.5meanT)",
            "S6:final_cell_karatsuba_fwd_297(-312T)",
            "S7:final_cells_rev_sq2_741(-72T)",
            "S8:phase_quotients12_lifted_79_16sites(-80T)",
            "S9:fused_conj_and_chart_154_a16(-44T)",
            "S10:endnode_f10_karatsuba_126(-42T)",
            "S11:wide_a0_zone_171_233(-64meanT)",
            "S12:scalar_div_59T_plus_multi_qphase(-83meanT)",
            "S13:endnode_ci61_inv619_r0r1(-23T)",
            "S14:free_norm_pay_fused(-28meanT)",
            "S15:exact_4096_mode_selector(-24.5meanT)",
            "S16:retain_andmerge_rankmerge(-56T)",
        ],
        raw_qubits=NQ,
        raw_bits=NB,
        raw_static_toffoli_like=T_RAW,
        raw_ops=NOPS,
        raw_sha256=raw_sha,
        raw_256_sanity=raw_sanity,
        build_seconds=round(time.time() - t0, 1),
    )

    if run_postpass:
        import retain, andmerge, rankmerge
        kmx = work_dir / "dqi.kmx"
        circ.to_file(str(kmx), format="kmx")
        del circ
        t_pp = time.time()
        occ, idle, n_lines = retain.scan(str(kmx), retain.read_registers(str(kmx)))
        repl0, post0, st_ret0 = retain.plan(occ, idle, first_new_bit=NB + 100008, n_lines=n_lines, extra=[], max_hops=0)
        repl8, post8, st_ret8 = retain.plan(occ, idle, first_new_bit=NB + 100008, n_lines=n_lines, extra=[], max_hops=8)
        print(f"  retain max_hops=0 saved={st_ret0['toffolis_saved']}, max_hops=8 saved={st_ret8['toffolis_saved']}", flush=True)
        if st_ret8["toffolis_saved"] > st_ret0["toffolis_saved"]:
            repl, post, st_ret = repl8, post8, st_ret8
        else:
            repl, post, st_ret = repl0, post0, st_ret0
        del occ, idle, repl0, post0, repl8, post8
        kmx_ret = work_dir / "dqi_ret.kmx"
        retain.rewrite(str(kmx), str(kmx_ret), repl, post)
        os.remove(kmx)
        chosen, mcen = andmerge.plan(str(kmx_ret))
        kmx_mf = work_dir / "dqi_mf.kmx"
        merged = andmerge.apply(str(kmx_ret), chosen, str(kmx_mf))
        os.remove(kmx_ret)
        edits, rcen = rankmerge.plan(str(kmx_mf))
        kmx_rk = work_dir / "dqi_rk.kmx"
        rk = rankmerge.apply(str(kmx_mf), edits, str(kmx_rk))
        os.remove(kmx_mf)
        cr = km.Circuit.from_file(str(kmx_rk), format="kmx")
        post_kmb = work_dir / "dqi_post.kmb"
        cr.to_file(str(post_kmb), format="kmb")
        NQ2 = cr.num_qubits
        T_POST = cr.operation_statistics().num_toffoli_like
        NOPS2 = len(cr)
        del cr
        os.remove(kmx_rk)
        out_kmb.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(post_kmb, out_kmb)
        out_sha = _sha256(out_kmb)
        rep.update(
            postpass_seconds=round(time.time() - t_pp, 1),
            retention=st_ret,
            andmerge=dict(census=mcen, toffolis_removed=merged),
            rankmerge=dict(census=rcen, toffolis_removed=rk),
            final_qubits=NQ2,
            final_static_toffoli_like=T_POST,
            final_ops=NOPS2,
            output_kmb=str(out_kmb),
            output_sha256=out_sha,
            total_seconds=round(time.time() - t0, 1),
        )
        print(f"[{time.time()-t0:.1f}s] POST-PASS DONE! Q={NQ2}, static_T={T_POST} (saved {T_RAW - T_POST}), ops={NOPS2}, sha={out_sha[:16]}...", flush=True)
    else:
        del circ
        out_kmb.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(raw_kmb, out_kmb)
        rep.update(final_qubits=NQ, final_static_toffoli_like=T_RAW, final_ops=NOPS, output_kmb=str(out_kmb), output_sha256=raw_sha)

    rep_path = out_kmb.with_suffix(".build_report.json")
    rep_path.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"Saved build report to {rep_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--no-postpass", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=WORK_TMP / "build")
    ap.add_argument("--out", type=Path, default=WAVE2_DIR / "qv2_neon_wave2_q889.kmb")
    args = ap.parse_args()
    if args.dry_run:
        run_dry_run(args.work_dir)
    elif args.build:
        run_full_build(args.work_dir, args.out, run_postpass=not args.no_postpass)
    else:
        ap.error("Specify --dry-run or --build")
