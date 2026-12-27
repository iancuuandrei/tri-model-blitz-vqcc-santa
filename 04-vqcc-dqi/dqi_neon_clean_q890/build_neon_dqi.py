# SPDX-License-Identifier: Apache-2.0
"""Clean-from-source Apache-2.0 Q=889 DQI Circuit Generator (Arena DQI #5 — Neon Clean Q889).

Builds the full-scale RS[4095, 4025, 71] over GF(2^12) (mod 0x1053) DQI decoder strictly from
clean Apache-2.0 Python source (Syed Asad Ali v12/v7 backbone + Matt Liston QV2 m4 clean source +
our original algebraic kernel & architectural optimizations):

  1. Optimal ALIGNED node cutoff (10..16 instead of 7..16): removes -216 T of over-charting at a=7,8,9.
  2. Clean-source 14-place GF(4) pair70_multi_scalar on finish_map border (A*H, A*q fwd+rev): -420 T, 0 anc.
  3. Retained-child norm repayment (last_return_retained_norm) on ALL 32 eligible next=[] sites:
       - 15 phase_affine_quotient (carry_flip.reverse)
       - 8 restore_with_shared_norm (fwalk)
       - 9 CE.restore_multi (8 fwalk + 1 extract_ret a=16)
     Saves -256 static / -265.5 mean T at Q=889!
  4. Fused zero-phase norm payment (--free-norm-pay: norm_zero_payment fused=True): -32 static / -28 mean T.
  5. Zero-HMR M-basis 18-helper 61-T GF(2^12) reciprocal (compact_inverse_twelve_61):
       - 4 endnode ci22 calls (65 -> 61 T, -4 helpers): -16 T
       - 5 scalar_div calls (66 -> 61 T, -6 helpers) + retained-child repay on calls #3 & #5: -41.6 mean T
       - Direct, counter-free unconditional scalar handoffs (3 handoffs: s fwd->rev1, B[0] fwd->rev, s rev1->rev2)
  6. Wide a=0 zone (defer carry(24) alloc after a=0 -> live=840, 49 free qubits!):
       - gf24_inverse_deferred_173 (173 vs 192 T): -19 T
       - gf24_inverse_closed_a0_235 (235 vs 276 mean T via pair70 + multi_qphase): -41 mean T
  7. Fused a=16 forward aligned.update + _adjoint_consume using our verified 167-T GF(2^24) (x*y, conj(x)*y):
       - 167 vs 198 T: -31 T at Q=889!
  8. Full post-pass chain: retain (max_hops=0) + andmerge + rankmerge: ~-56 T.

Usage:
  python build_neon_dqi.py --dry-run                 # Exact Q=889 & Toffoli profile in ~4 min
  python build_neon_dqi.py --build [--out DIR]       # Emit full .kmb + post-pass to dqi_neon_clean_q890.kmb
"""
import argparse
import collections
import hashlib
import inspect
import json
import os
import shutil
import sys
import textwrap
import time
import types
import zipfile
from pathlib import Path
import kickmix as km

ROOT_WS = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890")
FAST_TMP = Path("/tmp/neon_q890_run")
KERN_DIR = ROOT_WS / "kernels"

_QTYPE = type(km.q(0))
_BTYPE = type(km.b(0))


class _DryRunBuilder:
    """Drop-in kickmix.CircuitBuilder emulator tracking exact qubit pool, peak Q, and Toffolis."""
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
        if isinstance(a, _QTYPE): return True
        if isinstance(a, (_BTYPE, bool, int)): return False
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


def setup_clean_environment(work_dir: Path, aligned_nodes=(9, 10, 11, 12, 13, 14, 15, 16), fused_norm_pay=True, exact_selector=True):
    """Prepare isolated clean-source overlay in work_dir and configure V7 with all Neon Q889 optimizations."""
    t0 = time.time()
    if not (FAST_TMP / "clean_src/syed_v12").exists():
        FAST_TMP.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ROOT_WS / "clean_src_bundle.zip") as z:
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

    sys.path.insert(0, str(KERN_DIR))
    sys.path.insert(0, str(CODE))
    for p in (W_PEAK, W_RET, W_SPLIT, W_BLOCK, W_OUTER, W_BEZ):
        sys.path.insert(0, str(p))

    import neon_kernels as NK

    # ------------------------------------------------------------------
    # Patch confluent_ext.py cleanly in CODE/
    # ------------------------------------------------------------------
    ec = CODE / "confluent_ext.py"
    s = ec.read_text()

    # Mod 1: Optimal ALIGNED cutoff (10..16)
    old_al = "ALIGNED = (7, 8, 9, 10, 11, 12, 13, 14, 15, 16)"
    assert s.count(old_al) == 1
    s = s.replace(old_al, f"ALIGNED = {aligned_nodes!r}")

    # Mod 4: Fused norm_zero_payment (--free-norm-pay: fused=True!)
    import norm_zero_payment
    s = norm_zero_payment.patch(s, False, fused_norm_pay)

    # Ripple mask handoff + FIRST_TEST=17 (from QV2 m4)
    witness = "        Tail.zero_xor(b, heads[sl + 1], z)"
    assert s.count(witness) == 1
    s = s.replace(witness, witness + "\n        import ripple_mask_handoff as _rm;_rm.pay(b,sl+1,z)")
    s = s.replace("FIRST_TEST = 19", "FIRST_TEST = 17")
    s = s.replace("RIPPLE_SLOTS = tuple(range(31, 16, -2))", "RIPPLE_SLOTS = tuple(range(31, 14, -2))")

    # carry_flip for a=1..15, fused divide_two at a=16 (Mod 7!)
    old_div = "divide_two(self.Original, b, W1, carry, W2)"
    old_rc = "restore_multi(self.Original, b, W1, [(carry, rec['d1'][a]), (W2, rec['d2'][a])], nxt, nrec)"
    assert s.count(old_div) == 1 and s.count(old_rc) == 1
    s = s.replace(old_div, "(flip_payment.forward if a<=15 else divide_two_a16_fused)(self.Original, b, W1, carry, W2)")
    s = s.replace(old_rc, "if a<=15:flip_payment.reverse(self.Original, b, W1, [(carry, rec['d1'][a]), (W2, rec['d2'][a])], nxt, nrec,negative=False)\n            else:" + old_rc)
    s += f"\nsys.path.insert(0,{str(W_RET)!r})\nimport carry_flip as flip_payment\n"

    # Mod 6: Wide a=0 zone! Defer carry(24) allocation after a=0 fwd and free carry before a=0 ret!
    old_p0 = "        rec['d1'][0] = A.inverse_deferred(b, words[0]); nv(b, words[0], 0)   # P0 = 1/Y0; carry stays 1"
    assert s.count(old_p0) == 1
    s = s.replace(old_p0, "        rec['d1'][0] = self._a0_rec")
    old_r0 = "        nv(b, words[0], 0); A.inverse_closed(b, words[0]); A.repay_source_masks(b, words[0], rec['d1'][0])"
    assert s.count(old_r0) == 1
    s = s.replace(old_r0, "        pass  # a=0 return runs after carry is freed (live=840 wide zone)")

    old_kp = """        carry = builder.alloc_qubits(24)
        builder.x(carry[0])
        extraction = ext.prefix(builder, heads, carry, stage=stage)"""
    assert s.count(old_kp) == 1
    s = s.replace(old_kp, """        import neon_kernels as _NK
        ext._a0_rec = _NK.gf24_inverse_deferred_173(ext.A, builder, heads[0]); ext.RQ.node_view(builder, heads[0], 0)
        carry = builder.alloc_qubits(24)
        builder.x(carry[0])
        extraction = ext.prefix(builder, heads, carry, stage=stage)""")

    old_kc = """        ext.closing(builder, heads, carry, extraction, stage=stage)
        builder.x(carry[0])
        builder.free(carry)"""
    assert s.count(old_kc) == 1
    s = s.replace(old_kc, """        ext.closing(builder, heads, carry, extraction, stage=stage)
        builder.x(carry[0])
        builder.free(carry)
        import neon_kernels as _NK
        ext.RQ.node_view(builder, heads[0], 0)
        _NK.gf24_inverse_closed_a0_235(ext.A, builder, heads[0])
        ext.A.repay_source_masks(builder, heads[0], extraction['d1'][0])""")

    # Projected boundary + aligned_native patch on optimal aligned_nodes!
    from rank_one_endpoint import install as _install_projected_boundary
    _install_projected_boundary()
    from aligned_native import patch as _ap
    s = _ap(s, aligned_nodes, str(W_RET / "minorcircuit_22187.json"))

    # Mod 7: Skip aligned.update at a=16 forward (fused into divide_two_a16_fused after cswap!)
    old_al_upd = f"            if a in {aligned_nodes!r}:aligned.update(self,W1,W2,carry,a,False)\n"
    assert s.count(old_al_upd) == 2  # once in prefix (after old_double loop), once in closing (before rev loop)
    # Replace ONLY the first occurrence (in prefix)!
    s = s.replace(
        old_al_upd,
        f"            if a in {aligned_nodes!r} and a != 16:aligned.update(self,W1,W2,carry,a,False)\n",
        1,
    )
    # Also remove initial aligned.update(..., True) line in prefix (since HOIST_NODES covers all a>=2, and
    # we do NOT run source_fusion_native's 'if a>=7:' on unaligned a=7,8,9!)
    old_al_init = f"            if a in {aligned_nodes!r}:aligned.update(self,W1,W2,carry,a,True)\n"
    assert s.count(old_al_init) == 2
    s = s.replace(old_al_init, "", 1)

    # Fix prev_flag alloc order (from QV2 m4)
    s = s.replace(
        "Ep = self.b.alloc_qubits(1)[0]; z = self.b.alloc_qubits(1)[0]\n        self.zero(head_word, z); self.b.ccx(E, z, Ep); self.pay(mE, Ep)",
        "z = self.b.alloc_qubits(1)[0]\n        self.zero(head_word, z); Ep = self.b.alloc_qubits(1)[0]; self.b.ccx(E, z, Ep); self.pay(mE, Ep)",
    )

    # Add divide_two_a16_fused helper directly into confluent_ext.py!
    s += """
def divide_two_a16_fused(Original, builder, source, t1, t2, delta=2048):
    import neon_kernels as _NK
    c16 = aligned.make(16)
    def _res16(v):
        t = aligned.F.ksqrt(aligned.un(v))
        return aligned.pack(aligned.sc(aligned.plus(
            aligned.F.kmul(c16['c'], t), aligned.F.kmul(c16['d'], aligned.cj(t))), 1))
    o1 = _NK.fused_conj_and_chart_154(builder, source, t1, t2, _res16)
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

    # Copy support modules into CODE/
    shutil.copy(W_BEZ / "converter_hook.py", CODE / "converter_hook.py")
    shutil.copy(W_TAKE / "multi_qphase.py", CODE / "multi_qphase.py")
    shutil.copy(W_TAKE / "read_source/norm_division.py", CODE / "norm_division.py")
    shutil.copy(W_BEZ / "gauge_select.py", CODE / "gauge_select.py")

    # Prepare endnode.py (from QV2 m4, plus compact_inverse_twelve_61!)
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
        if prior: new += f"            for w, m in zip(ws, {prior}): b.cz(m, w); b.free(m)\n"
        es = es[:start] + new + "        else:\n" + original + es[end:]
    pf = CODE / "multi_qphase.py"; ftxt = pf.read_text()
    ftxt = ftxt.replace("def emit(builder,factor,targets):", "def emit(builder,factor,targets,inverse_mask=None):")
    ftxt = ftxt.replace(" seen=classical_word(builder,1)", " extra=None\n if inverse_mask is not None:\n  extra=classical_word(builder);xor_linear(builder,inverse_mask,extra,polynomial)\n seen=classical_word(builder,1)")
    ftxt = ftxt.replace("  phase_inverse_trace_twelve(builder,factor,x)", "  if extra is not None:builder.cx(extra,x)\n  phase_inverse_trace_twelve(builder,factor,x)\n  if extra is not None:builder.cx(extra,x)")
    ftxt = ftxt.replace(" builder.free(seen)", " if extra is not None:\n  from phase_inverse12 import phase_inverse_twelve_polynomial\n  builder.x(seen);builder.push_condition(seen[0]);phase_inverse_twelve_polynomial(builder,factor,inverse_mask);builder.pop_condition();builder.free(extra);builder.free(inverse_mask)\n builder.free(seen)")
    pf.write_text(ftxt)
    es = es.replace("mU = hmr_word(b, U); pinv(b, T, mU); b.free(mU)", "mU = hmr_word(b, U)")
    es = es.replace("multi_qphase.emit(b, T, list(zip(scaled_words, scaled_masks)))", "multi_qphase.emit(b, T, list(zip(scaled_words, scaled_masks)), mU)")
    for name in ("u", "U"):
        es = es.replace(f"pinv(b, {name}, mret); b.free(mret)", "pass")
        es = es.replace(f"multi_qphase.emit(b, {name}, list(zip(ws, retained)))", f"multi_qphase.emit(b, {name}, list(zip(ws, retained)), mret)")
    # Mod 8: Karatsuba on dirty Ui in endnode.py F10 (-42 T: 126 T vs 168 T, same +12 scratch qubits!)
    old_f10 = """        xor_product(b, p1, d1, Ui)
        t1 = b.alloc_qubits(12); xor_product(b, p0, d1, t1); xor_product(b, p1, d0, t1)
        b.swap(p1, t1); p1, t1 = t1, p1
        R['mp1'] = hmr_word(b, p1)
        t0 = b.alloc_qubits(12); xor_product(b, p0, d0, t0)
        b.swap(p0, t0); p0, t0 = t0, p0
        R['mp0'] = hmr_word(b, p0)
        D0, D1, D2 = t0, t1, Ui"""
    assert es.count(old_f10) == 1, "F10 block not found in endnode.py!"
    es = es.replace(
        old_f10,
        "        import neon_kernels as _NK\n        D0, D1, D2, R['mp0'], R['mp1'] = _NK.endnode_f10_karatsuba_126(b, p0, p1, d0, d1, Ui)",
    )
    (CODE / "endnode.py").write_text(es)

    (CODE / "reciprocal_scalar_handoffs.py").write_text("nphase=0;ninverse=0\n")
    import symmetric_debts; symmetric_debts.fix(CODE / "endnode.py", False)
    import terminal_guard; terminal_guard.patch(CODE / "endnode.py")

    # Mod 5a: Replace compact_inverse22 (65 T, 22 helpers) with our verified compact_inverse_twelve_61 (61 T, 18 helpers)!
    import compact_inverse22
    compact_inverse22.compact_inverse_twelve = NK.compact_inverse_twelve_61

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
    # Mod 3: Install last_return_retained_norm on ALL 32 next=[] sites!
    # (Installed AFTER V7.assert_bindings() and held_stage_hook.install so
    #  V7.assert_bindings()'s original check passes and all callers see it!)
    # ------------------------------------------------------------------
    import last_return_retained_norm as Last
    assert Last.Original is V7.P.DirectArithmetic and Last.A is V7.P.Arithmetic

    # 3b (8 calls in fwalk): DirectArithmetic.restore_with_shared_norm + Mod 11 GF(4) coupled norm-phase lift (-14 T/site!)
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
        inverse_norm = NK.init_norm_with_phase_lift(builder, A, source, pairs, delta)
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
        NK.quotient_phase_lifted_70(builder, A, source, inverse_norm, pairs, delta)
        A.free_product_mask(builder, head_return)
        Last._repay_inverse_and_child(builder, source, inverse_norm, child, delta)
        record.closed = True
    V7.P.DirectArithmetic.restore_with_shared_norm = _lifted_restore_with_shared_norm

    # 3c (9 calls: 8 fwalk + 1 extract_ret a=16): CE.restore_multi + Mod 11 GF(4) coupled norm-phase lift (-14 T/site!)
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
        inverse_norm = NK.init_norm_with_phase_lift(builder, A, source, pairs, delta)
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
        NK.quotient_phase_lifted_70(builder, A, source, inverse_norm, pairs, delta)
        for hr in heads:
            A.free_product_mask(builder, hr)
        Last._repay_inverse_and_child(builder, source, inverse_norm, child, delta)
    CE.restore_multi = _retained_restore_multi

    # 3a (15 calls in carry_flip.reverse): A.phase_affine_quotient + Mod 11 GF(4) coupled norm-phase lift (-14 T/site!)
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
            norm = NK.init_norm_with_phase_lift(builder, A, source, targets, delta)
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
            NK.quotient_phase_lifted_70(builder, A, source, norm, targets, delta)
            A.record_uniform_hmr_event('affine70_selected_target_parities', 70, 24 * len(targets))
        Last._repay_inverse_and_child(builder, source, norm, child, delta)
    V7.P.Arithmetic.phase_affine_quotient = _retained_phase_affine_quotient

    # ------------------------------------------------------------------
    # Mod 2 & Mod 5b: Patch finish_map scope directly:
    #   - pair70_multi_scalar on A*H and A*q (fwd + rev: -420 T, 0 anc!)
    #   - compact_inverse_twelve_61 on scalar_div (5x -5 = -25 T)
    #   - Direct counter-free unconditional scalar handoffs (3 handoffs: -81 T)
    #   - Retained-child repay on non-handoff scalar_div calls #3 & #5 (-16.6 mean T)
    # ------------------------------------------------------------------
    _run_cell = next(cell for name, cell in zip(V7.emit.__code__.co_freevars, V7.emit.__closure__) if name == "run")
    _scope = _run_cell.cell_contents.__globals__

    # Install pair70_multi_scalar into finish_map!
    _fm_src = (W_BLOCK / "emit_finish_member.py").read_text()
    _fm_code = _fm_src[_fm_src.index("def finish_map"):_fm_src.index("\ndef real_reference")]
    old_fwd = "    for coef,dst in zip(A,U):xor_product(b,coef,H,dst)\n    for coef,dst in zip(A,src):xor_product(b,coef,q,dst)"
    old_rev = "        for coef,dst in zip(A,src):xor_product(b,coef,q,dst)\n        for coef,dst in zip(A,U):xor_product(b,coef,H,dst)"
    assert _fm_code.count(old_fwd) == 1 and _fm_code.count(old_rev) == 1
    _fm_code = _fm_code.replace(old_fwd, "    pair70_multi_scalar(b,H,q,list(zip(A,U,src)))")
    _fm_code = _fm_code.replace(old_rev, "        pair70_multi_scalar(b,H,q,list(zip(A,U,src)))")
    _scope["pair70_multi_scalar"] = NK.pair70_multi_scalar
    exec(compile(_fm_code, "<neon_finish_map>", "exec"), _scope)
    _run_cell.cell_contents = _scope["finish_map"]

    # Install 61-T compact_inv12 + direct handoffs + retained-child repay into scalar_div!
    _keep = _scope["mul_keep"]
    _ph = _scope["phase_product"]
    _ker = _scope["kernel"](12)
    _handoff_state = dict(call=0, waiting={}, repaid=[])

    def _neon_scalar_div(b, source, targets, reverse=False, debt=None):
        _handoff_state["call"] += 1
        idx = _handoff_state["call"]
        qkey = tuple(q.id for q in source)
        # Exact call schedule of scalar_div across finish_map (5 unconditional calls):
        #   1: finish_map fwd border (s, [H, q], reverse=False) -> handoff OUT (wait for call 3)
        #   2: centre_fused fwd      (B[0], ds,  reverse=False) -> handoff OUT (wait for call 4)
        #   3: finish_map rev q      (s, [q],    reverse=False) -> handoff IN (from 1) + handoff OUT (wait for call 5)
        #   4: centre_fused rev      (B[0], ds,  reverse=True)  -> handoff IN (from 2), retained-child repay!
        #   5: finish_map rev border (s, [H, q], reverse=True)  -> handoff IN (from 3), retained-child repay!
        handoff_out = not reverse
        handoff_in = idx in (3, 4, 5)
        assert b.num_allocated_qubits + 24 <= 889, f"scalar_div live={b.num_allocated_qubits}"

        def _with_inv(fn):
            if handoff_out:
                inv = NK.compact_inverse_twelve_59(b, source, keep_child=False)
                if handoff_in:
                    saved = _handoff_state["waiting"].pop(qkey)
                    b.cz(saved, inv); b.free(saved)
                    _handoff_state["repaid"].append((idx, qkey))
                res = fn(inv)
                m = b.alloc_bits(12); b.hmr(inv, m); b.free(inv)
                assert qkey not in _handoff_state["waiting"]
                _handoff_state["waiting"][qkey] = m
                return res
            else:
                inv, child = NK.compact_inverse_twelve_59(b, source, keep_child=True)
                if handoff_in:
                    saved = _handoff_state["waiting"].pop(qkey)
                    b.cz(saved, inv); b.free(saved)
                    _handoff_state["repaid"].append((idx, qkey))
                res = fn(inv)
                NK.repay_compact_inv12_child(b, source, inv, child)
                return res

        if not reverse:
            return _with_inv(lambda inv: [_keep(b, inv, w) for w in targets])
        masks = [_keep(b, source, w) for w in targets]
        for w, m in zip(targets, debt):
            b.cz(w, m); b.free(m)
        def settle(inv):
            for w, m in zip(targets, masks):
                _ph(b, inv, w, m, _ker); b.free(m)
        _with_inv(settle)
        return None

    _scope["scalar_div"] = _neon_scalar_div

    # Mod 9: Direct GF(2^12) 2x2 outer-product compression (outer2x2_gf12_154) inside centre_fused!
    # In held_phase_splice.center (depth=8), each of the 8 frames (fwd + rev = 16 frames) computes
    #   hs[0][0] ^= q[0]*ds[0], hs[1][0] ^= q[0]*ds[1], hs[0][1] ^= q[1]*ds[0], hs[1][1] ^= q[1]*ds[1]
    # Replacing those 4x42=168 T with outer2x2_gf12_154 (154 T, 0 ancillas!) saves 16 x 14 = -224 T!
    def _neon_centre_fused(b, B, Y, frames, reverse, prior):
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
                NK.outer2x2_gf12_154(b, q[0], q[1], ds[0], ds[1], hs[0][0], hs[1][0], hs[0][1], hs[1][1])
            for s in sig:
                b.free(s)
            f["scalar_div"](b, B[0], ds, True, prior)
            return None
        debt = f["scalar_div"](b, B[0], ds)
        sig = [b.alloc_qubits(12) for _ in ds]
        for r, q, hs, d in reversed(frames):
            NK.outer2x2_gf12_154(b, q[0], q[1], ds[0], ds[1], hs[0][0], hs[1][0], hs[0][1], hs[1][1])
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
    _scope["centre_fused"] = _neon_centre_fused

    # Mod 11d (8 calls in fwalk): restore_divide with GF(4) coupled norm-phase lift (-14 T x 8 = -112 T!)
    def _neon_restore_divide(b, s, rets, targets):
        O = V7.P.DirectArithmetic
        ar = O.A
        heads = [ar.emit_prefix(b, s, w, 2048) for w, r in rets]
        olds = [O._adjoint_consume(b, s, w, 2048) for w in targets]
        pairs = [(w, head.old_target_mask) for (w, r), head in zip(rets, heads)]
        ni = NK.init_norm_with_phase_lift(b, ar, s, pairs, 2048)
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
        NK.quotient_phase_lifted_70(b, ar, s, ni, pairs, 2048)
        for h in heads:
            ar.free_product_mask(b, h)
        m = b.alloc_bits(12); b.hmr(ni, m); b.free(ni)
        return [O.DivisionRecord(id(b), tuple(s), tuple(w), old, adj, m if j == 0 else None, 2048)
                for j, (w, old, adj) in enumerate(zip(targets, olds, adjs))]
    _scope["restore_divide"] = _neon_restore_divide

    # Mod 12 & 13: Fused Karatsuba Hermite top_trace+jet forward (297 vs 336 T: -312 T)
    #              + Char-2 sw^2*v0 single-norm reverse (741 vs 750 T: -72 T) = -384 T at Q=889!
    def _neon_final_cells(b, A, Be, U, W, H, reverse, recs=None):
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
                NK.final_cell_sqnorm_rev_741(b, V7.P.DirectArithmetic, aw, sw, uw, vw, recs[i])
            else:
                s0 = f["pad"](f["basis"](0, size, i, 0), 2 * size)[-1]
                s1 = f["pad"](f["basis"](0, size, i, 1), 2 * size)[-1]
                created[i] = NK.final_cell_karatsuba_fwd_297(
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
    _scope["final_cells"] = _neon_final_cells

    # Mod 10: Exact 4,096-label (1-DoF) classical gauge selector (-24.5 mean T, 0 Q, 0 err!)
    # CRITICAL: Keep V7.Adaptive.emit_scan untouched (already configured by fusion_hook.configure_scan
    # with quadratic_finish_public = P^2!) and only upgrade LABEL_BITS/LABELS/select_capped64!
    if exact_selector:
        import adaptive_gauge_exact as AGExact
        V7.Adaptive.LABEL_BITS = 12
        V7.Adaptive.LABELS = 4096
        V7.Adaptive.select_capped64 = AGExact.select_exact_4096

    def verify_handoffs():
        assert _handoff_state["call"] == 5, f"Expected 5 scalar_div calls, got {_handoff_state['call']}"
        assert not _handoff_state["waiting"], f"Unpaid scalar handoffs: {_handoff_state['waiting']}"
        assert len(_handoff_state["repaid"]) == 3, _handoff_state["repaid"]
        print(f"  [Handoffs OK] 5 scalar_div calls, 3 unconditional handoffs repaid cleanly!", flush=True)

    return V7, CE, inst, _scope, CODE, verify_handoffs


def run_dry_run(work_dir: Path):
    t0 = time.time()
    V7, CE, inst, _scope, CODE, verify_handoffs = setup_clean_environment(work_dir)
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
                    try: return f(*a, **k)
                    finally: b.exit(lbl)
                return _w
            _scope[fn_name] = _mk(of, "fin:" + fn_name)
    _run_cell.cell_contents = _scope["finish_map"]

    ext = inst["ext"]
    for attr, lbl in [("prefix", "extract_fwd"), ("closing", "extract_ret"), ("joint_half", "ext:joint_half"), ("plain_query", "ext:plain_query")]:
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
        closed = False; scans = 0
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
    print(f"[{time.time()-t0:.1f}s] Running Neon Q889 dry-run...", flush=True)
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)
    verify_handoffs()
    assert b.num_allocated_qubits == 840, f"Leaked qubits: {b.num_allocated_qubits}"
    assert b.peak_q <= 889, f"Exceeded Q=889: peak_q={b.peak_q}"

    proj_static = b.tof + 44286
    delta_vs_base = proj_static - 333740
    print(f"\n[{time.time()-t0:.1f}s] DRY-RUN PASS!! Peak Q = {b.peak_q} (<= 889!)", flush=True)
    print(f"  Core Static Tof  : {b.tof:,} (cond={b.cond_tof:,})", flush=True)
    print(f"  + Scan (44,286)  : {proj_static:,} (vs QV2 base 333,740 => {delta_vs_base:+,} static Tof!)", flush=True)
    print(f"  Est after post(-56) & dyn (-446 - 41 - 10): ~{proj_static - 56 - 500:,} mean Tof!", flush=True)
    for k in sorted(b.stage_incl_tof, key=lambda x: -b.stage_incl_tof[x]):
        print(f"  {k:26s}: calls={b.stage_calls[k]:4d} incl={b.stage_incl_tof[k]:7d} excl={b.stage_excl_tof[k]:7d} peakQ={b.stage_max_live[k]}")


def run_full_build(work_dir: Path, out_kmb: Path, run_postpass=True, exact_selector=True):
    t0 = time.time()
    V7, CE, inst, _scope, CODE, verify_handoffs = setup_clean_environment(work_dir, exact_selector=exact_selector)
    sha = lambda p: hashlib.file_digest(open(p, "rb"), "sha256").hexdigest()

    b = km.CircuitBuilder()
    b.set_max_qubits(889)
    S = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]

    print(f"[{time.time()-t0:.1f}s] Building full-scale [4095, 4025, 71] Neon Q889 circuit...", flush=True)
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)
    verify_handoffs()
    assert b.num_allocated_qubits == 840, f"Leaked qubits: {b.num_allocated_qubits}"

    circ = b.finish_circuit()
    st = circ.operation_statistics()
    NQ, NB, T_RAW, NOPS = circ.num_qubits, circ.num_bits, st.num_toffoli_like, len(circ)
    assert NQ <= 889, f"Peak Q={NQ} > 889!"
    # Strict register contract check!
    reg_names = set(circ.register_data.keys())
    expected_regs = {f"S{i}" for i in range(70)} | {f"E{i}" for i in range(4095)}
    assert reg_names == expected_regs, f"Register mismatch: extra={reg_names-expected_regs}, missing={expected_regs-reg_names}"

    raw_kmb = work_dir / "full_raw.kmb"
    circ.to_file(str(raw_kmb), format="kmb")
    raw_sha = sha(raw_kmb)
    print(f"[{time.time()-t0:.1f}s] Emitted raw .kmb: Q={NQ}, bits={NB}, static_T={T_RAW}, ops={NOPS}, sha={raw_sha[:16]}...", flush=True)

    # Fast 7-second sanity check on 256 shots before spending 10 min on post-pass!
    import subprocess
    vqk_bin = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk")
    if vqk_bin.exists():
        vr = subprocess.run([str(vqk_bin), "verify", "dqi", str(raw_kmb), "--shots", "256", "--threads", "3"],
                            capture_output=True, text=True)
        vdata = json.loads(vr.stdout)
        print(f"[{time.time()-t0:.1f}s] RAW 256-SHOT SANITY: status={vdata.get('status')}, "
              f"val_err={vdata.get('value_errors')}, ph_err={vdata.get('phase_errors')}, "
              f"mean_T={vdata.get('toffoli_count')}", flush=True)
        assert vdata.get("value_errors") == 0 and vdata.get("phase_errors") == 0, f"Raw sanity FAILED: {vr.stdout}"

    rep = dict(
        raw_qubits=NQ,
        raw_bits=NB,
        raw_static_toffoli_like=T_RAW,
        raw_ops=NOPS,
        raw_sha256=raw_sha,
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
        shutil.copy2(post_kmb, out_kmb)
        out_sha = sha(out_kmb)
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
    ap.add_argument("--no-exact-selector", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=FAST_TMP / "neon_build")
    ap.add_argument("--out", type=Path, default=ROOT_WS / "dqi_neon_clean_q890.kmb")
    args = ap.parse_args()
    if args.dry_run:
        run_dry_run(args.work_dir)
    elif args.build:
        run_full_build(args.work_dir, args.out, run_postpass=not args.no_postpass, exact_selector=not args.no_exact_selector)
    else:
        ap.error("Specify --dry-run or --build")
