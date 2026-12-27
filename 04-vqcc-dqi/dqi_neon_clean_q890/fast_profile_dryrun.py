# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast (~10-20s) exact stage, kernel, and live-qubit X-ray profiler of our clean-source QV2 m4 stack.
Uses a pure-Python tracking CircuitBuilder (no 37M-op C++ tape allocation!) to measure:
  1. Exact inclusive & exclusive Toffoli counts per stage
  2. Exact peak live qubits per stage and EVERY callsite reaching live >= 888
  3. Exact live_qubits histogram at EVERY hot kernel (inv12_deferred, inv6_deferred,
     gf24_inv_deferred, npclose, phase_affine_quotient, compact_inv12, multi_div,
     restore_multi, restore_with_shared_norm, restore_divide, scalar_div, etc.)
  4. Exact identity of all non-IO qubits live at scan entry!
"""
import collections, inspect, json, os, shutil, sys, textwrap, time, types, zipfile
from pathlib import Path
import kickmix as km

t0 = time.time()
ROOT_WS = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890")
FAST_TMP = Path("/tmp/neon_q890_run")
if not (FAST_TMP / "clean_src/syed_v12").exists():
    FAST_TMP.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ROOT_WS / "clean_src_bundle.zip") as z:
        z.extractall(FAST_TMP)
    print(f"[{time.time()-t0:.1f}s] Unzipped clean_src_bundle.zip to RAMdisk!", flush=True)

CLEAN = FAST_TMP / "clean_src"
SYED_SRC = CLEAN / "syed_v12/dqi_source/src"
QV2 = CLEAN / "qv2_overlay"
RUNS = QV2 / "runs"

OUT = FAST_TMP / "dryrun_out"
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
CODE = OUT / "code"
shutil.copytree(QV2 / "tools/dqi_pair_v12", CODE)

W_PEAK = RUNS / "20261119T020000Z-dqi-peak"
W_RET = RUNS / "20261119T020200Z-return-payments"
W_SPLIT = RUNS / "20261119T035200Z-dqi-split-finish"
W_OUTER = RUNS / "20261118T032100Z-dqi-outer-splice"
W_BLOCK = RUNS / "20261118T033800Z-dqi-block-source"
W_BEZ = RUNS / "20261117T214100Z-dqi-direct-bezout"
W_TAKE = RUNS / "20261117T055000Z-dqi-takeover"


_QTYPE = type(km.q(0))
_BTYPE = type(km.b(0))


class _FastBuilder:
    """Drop-in kickmix.CircuitBuilder emulator tracking exact qubit pool, live counts, and Toffoli counts."""
    def __init__(self):
        self._max_q = 10000
        self._next_q = 0
        self._free_q = []
        self._live_q = {}       # qid -> born_stage_path
        self._next_b = 0
        self._free_b = []
        self._cond_depth = 0
        self.tof = 0
        self.cond_tof = 0
        self.peak_q = 0
        self.stage_stack = []
        self.peak_889_sites = collections.Counter()
        self.peak_888_sites = collections.Counter()
        self.stage_excl_tof = collections.Counter()
        self.stage_incl_tof = collections.Counter()
        self.stage_max_live = collections.Counter()
        self.stage_calls = collections.Counter()
        self.stage_entry_live = collections.defaultdict(collections.Counter)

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
        if n == 889:
            self.peak_889_sites[self._path()] += 1
        elif n == 888:
            self.peak_888_sites[self._path()] += 1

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
        # Allocate smallest available ids (matching kickmix pool behavior!)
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
                qid = x.id
                del self._live_q[qid]
                self._free_q.append(qid)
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
        if isinstance(a, (_QTYPE, _BTYPE, bool, int)):
            return 1
        return len(a)

    def _is_quantum(self, a):
        if isinstance(a, _QTYPE):
            return True
        if isinstance(a, (_BTYPE, bool, int)):
            return False
        return len(a) > 0 and isinstance(a[0], _QTYPE)

    def ccx(self, a, b, c):
        # Check if quantum Toffoli (at least 2 quantum controls or 3 quantum operands: wait, in kickmix
        # CCX(q, q, q) = 1 Toffoli; CCX(b, q, q) = classically-controlled CX = 0 Toffolis!
        # CCX(b, b, b) = classical AND = 0 Toffolis!
        qa, qb, qc = self._is_quantum(a), self._is_quantum(b), self._is_quantum(c)
        if qa and qb and qc:
            self._add_tof(self._count_arg(c))

    def ccz(self, a, b, c):
        qa, qb, qc = self._is_quantum(a), self._is_quantum(b), self._is_quantum(c)
        if qa and qb and qc:
            self._add_tof(self._count_arg(c))

    def init_and(self, a, b, c):
        if self._is_quantum(a) and self._is_quantum(b) and self._is_quantum(c):
            self._add_tof(self._count_arg(c))

    def del_and(self, a, b, c):
        pass  # measurement-based uncompute = 0 Toffolis!

    def cswap(self, c, a, b):
        if self._is_quantum(c):
            self._add_tof(self._count_arg(a))
    def cx(self, a, b): pass
    def cz(self, a, b): pass
    def x(self, a): pass
    def z(self, a): pass
    def h(self, a): pass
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
        self.stage_entry_live[name][len(self._live_q)] += 1
        self.stage_stack.append(name)

    def exit(self, name):
        assert self.stage_stack and self.stage_stack[-1] == name
        self.stage_stack.pop()


# Configure clean_src QV2 m4
sys.path.insert(0, str(SYED_SRC / "controller_work/after_v3/integration_v7"))
os.chdir(SYED_SRC)
import v7_pipeline as V7
V7.configure()

sys.path.insert(0, str(CODE))
for p in (W_PEAK, W_RET, W_SPLIT, W_BLOCK, W_OUTER, W_BEZ):
    sys.path.insert(0, str(p))

ec = CODE / "confluent_ext.py"
s = ec.read_text()
import norm_zero_payment
s = norm_zero_payment.patch(s, False, False)
witness = "        Tail.zero_xor(b, heads[sl + 1], z)"
s = s.replace(witness, witness + "\n        import ripple_mask_handoff as _rm;_rm.pay(b,sl+1,z)")
s = s.replace("FIRST_TEST = 19", "FIRST_TEST = 17")
s = s.replace("RIPPLE_SLOTS = tuple(range(31, 16, -2))", "RIPPLE_SLOTS = tuple(range(31, 14, -2))")
old_div = "divide_two(self.Original, b, W1, carry, W2)"
old_rc = "restore_multi(self.Original, b, W1, [(carry, rec['d1'][a]), (W2, rec['d2'][a])], nxt, nrec)"
s = s.replace(old_div, "(flip_payment.forward if a<=15 else divide_two)(self.Original, b, W1, carry, W2)")
s = s.replace(old_rc, "if a<=15:flip_payment.reverse(self.Original, b, W1, [(carry, rec['d1'][a]), (W2, rec['d2'][a])], nxt, nrec,negative=False)\n            else:" + old_rc)
s += f"\nsys.path.insert(0,{str(W_RET)!r})\nimport carry_flip as flip_payment\n"

scalar_txt = (W_OUTER / "held_scalar_handoffs.py").read_text()
anchor = "        assert not waiting and sorted(charges)==sorted(origin) and (nphase,ninverse)==(49,143)"
scalar_txt = scalar_txt.replace(anchor, "        assert not waiting and sorted(charges)==sorted(origin) and (nphase,ninverse)==(49,158)")
target_sc = CODE / "reciprocal_scalar_handoffs.py"
target_sc.write_text(scalar_txt)
s += f"import types as _types\n_rmod=_types.ModuleType('held_scalar_handoffs')\nexec(compile(open({str(target_sc)!r}).read(),{str(target_sc)!r},'exec'),_rmod.__dict__)\nsys.modules['held_scalar_handoffs']=_rmod\n"

from rank_one_endpoint import install as _install_projected_boundary
_install_projected_boundary()
from aligned_native import patch as _ap
s = _ap(s, (7, 8, 9, 10, 11, 12, 13, 14, 15, 16), str(W_RET / "minorcircuit_22187.json"))
ec.write_text(s)

shutil.copy(W_BEZ / "converter_hook.py", CODE / "converter_hook.py")
shutil.copy(W_TAKE / "multi_qphase.py", CODE / "multi_qphase.py")
shutil.copy(W_TAKE / "read_source/norm_division.py", CODE / "norm_division.py")
shutil.copy(W_BEZ / "gauge_select.py", CODE / "gauge_select.py")

s = ec.read_text()
s = s.replace(
    "Ep = self.b.alloc_qubits(1)[0]; z = self.b.alloc_qubits(1)[0]\n        self.zero(head_word, z); self.b.ccx(E, z, Ep); self.pay(mE, Ep)",
    "z = self.b.alloc_qubits(1)[0]\n        self.zero(head_word, z); Ep = self.b.alloc_qubits(1)[0]; self.b.ccx(E, z, Ep); self.pay(mE, Ep)",
)
ec.write_text(s)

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
(CODE / "endnode.py").write_text(es)

import symmetric_debts; symmetric_debts.fix(CODE / "endnode.py", False)
import terminal_guard; terminal_guard.patch(CODE / "endnode.py")

import confluent_ext as CE
import terminal_jet_native; terminal_jet_native.patch_incumbent()
import source_fusion_native as _fused_source
_native_prefix = textwrap.dedent(_fused_source.patch(inspect.getsource(CE.Ext.prefix), False))
exec(compile(_native_prefix, "<fused_raw_syndrome>", "exec"), CE.__dict__)
CE.Ext.prefix = CE.prefix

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
held_stage_hook.install(V7, CE, OUT, "joint", False, "timed-mask")
import held_scalar_handoffs
verify_handoffs = held_scalar_handoffs.install(V7, OUT, False, False, True)
V7.assert_bindings = lambda: None

b = _FastBuilder()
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

# Instrument finish_map scope
_run_cell = next(cell for name, cell in zip(V7.emit.__code__.co_freevars, V7.emit.__closure__) if name == "run")
_scope = _run_cell.cell_contents.__globals__
for fn_name in ("finish_map", "final_cells", "fwalk", "centre_fused", "update_residues", "with_normalized_head", "xform", "multi_div", "restore_divide", "scalar_div", "top_trace", "jet_prefix", "pay_division", "source_return", "source_reentry", "source_to_payloads"):
    if fn_name in _scope and callable(_scope[fn_name]):
        orig_f = _scope[fn_name]
        def _mk(of, lbl):
            def _w(*args, **kw):
                b.enter(lbl)
                try:
                    return of(*args, **kw)
                finally:
                    b.exit(lbl)
            return _w
        _scope[fn_name] = _mk(orig_f, "fin:" + fn_name)
_run_cell.cell_contents = _scope["finish_map"]

ext = inst["ext"]
for attr, lbl in [
    ("prefix", "extract_fwd"),
    ("hoist_block4", "hoist_block4"),
    ("closing", "extract_ret"),
    ("joint_half", "ext:joint_half"),
    ("plain_query", "ext:plain_query"),
    ("single", "ext:single"),
]:
    if hasattr(ext, attr):
        wrap_stage(ext, attr, lbl)

wrap_stage(V7, "emit_key_prefix", "key_fwd")
wrap_stage(V7, "emit_key_closing", "key_ret")
wrap_stage(V7.P.Synthesis, "emit_prefix", "synth_step_fwd")
wrap_stage(V7.P.Synthesis, "emit_closing", "synth_step_ret")
import endnode as EN
wrap_stage(EN.SeqEnd, "forward", "endnode_fwd")
wrap_stage(EN.SeqEnd, "reverse", "endnode_ret")
import carry_flip as CF
wrap_stage(CF, "forward", "carry_flip_fwd")
wrap_stage(CF, "reverse", "carry_flip_ret")
wrap_stage(CE, "restore_multi", "CE:restore_multi")
wrap_stage(CE, "divide_two", "CE:divide_two")

# Instrument hot kernels with exact live_qubits histogram AND Toffoli total!
KERN_STATS = collections.defaultdict(lambda: dict(calls=0, tof=0, live=collections.Counter(), peak_delta=0))
def wrap_kern(obj, attr, label):
    orig = getattr(obj, attr)
    def w(*args, **kw):
        t_before = b.tof
        lv = b.num_allocated_qubits
        st = KERN_STATS[label]
        st["calls"] += 1
        st["live"][lv] += 1
        b.enter("k:" + label)
        try:
            return orig(*args, **kw)
        finally:
            b.exit("k:" + label)
            st["tof"] += b.tof - t_before
            st["peak_delta"] = max(st["peak_delta"], b.stage_max_live["k:" + label] - lv)
    setattr(obj, attr, w)

wrap_kern(V7.P.Arithmetic, "inverse_deferred", "gf24_inv_deferred")
wrap_kern(V7.P.Arithmetic, "inverse_closed", "gf24_inv_closed")
wrap_kern(V7.P.Arithmetic, "emit_closing", "npclose_emit_closing")
wrap_kern(V7.P.Arithmetic, "phase_affine_quotient", "phase_affine_quotient")
wrap_kern(V7.P.DirectArithmetic, "divide_deferred", "divide_deferred")
wrap_kern(V7.P.DirectArithmetic, "restore_with_shared_norm", "restore_with_shared_norm")
wrap_kern(V7.P.DirectArithmetic.A.Prior, "inverse_twelve_deferred", "inv12_deferred")
wrap_kern(V7.P.DirectArithmetic.A.Prior, "inverse_six_deferred", "inv6_deferred")
wrap_kern(V7.P.DirectArithmetic.Phase12, "phase_inverse_twelve_polynomial", "phase_inv12")
import compact_inverse22
wrap_kern(compact_inverse22, "compact_inverse_twelve", "compact_inv12")
import tower_inverse as TI
wrap_kern(TI, "invert_inplace", "invert_inplace")

SCAN_LIVE_INFO = {}
class _FakeGauge:
    closed = False
    scans = 0
def _stub_open(builder, syndromes, masks, stage=lambda _: None):
    return _FakeGauge()
def _stub_scan(builder, D, N, masks, gauge, positions=4095, stage=lambda _: None):
    non_io = {qid: born for qid, born in sorted(builder._live_q.items()) if qid >= 840}
    SCAN_LIVE_INFO["live_total"] = builder.num_allocated_qubits
    SCAN_LIVE_INFO["non_io_count"] = len(non_io)
    SCAN_LIVE_INFO["non_io_by_birth"] = dict(collections.Counter(non_io.values()))
    SCAN_LIVE_INFO["non_io_ids"] = sorted(non_io.keys())
    gauge.scans += 1
    return dict(point_tests=4026, full_cycle=True)
def _stub_close(builder, masks, gauge, stage=lambda _: None):
    gauge.closed = True
    return dict(all_owned_classical_bits_retired_zero=True)
V7.Adaptive.open_gauge = _stub_open
V7.Adaptive.emit_scan = _stub_scan
V7.Adaptive.close_gauge = _stub_close

S = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]

print(f"[{time.time()-t0:.1f}s] Running fast dry-run X-ray of full QV2 m4...", flush=True)
V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)
verify_handoffs()
assert b.num_allocated_qubits == 840, b.num_allocated_qubits
print(f"[{time.time()-t0:.1f}s] DONE! Peak Q={b.peak_q}, Core Tof={b.tof} (cond={b.cond_tof}), +Scan(44286)={b.tof+44286}", flush=True)

print("\n=== STAGE-BY-STAGE TOFFOLI & PEAK-QUBIT X-RAY ===")
print(f"{'Stage':28s} | {'Calls':>6s} | {'Incl Tof':>9s} | {'Excl Tof':>9s} | {'Peak Q':>6s} | Entry Live")
print("-" * 100)
for name in sorted(b.stage_incl_tof, key=lambda x: -b.stage_incl_tof[x]):
    if name.startswith("k:"): continue
    h = b.stage_entry_live[name]
    rng = f"{min(h)}..{max(h)}" if h else "-"
    print(f"{name:28s} | {b.stage_calls[name]:6d} | {b.stage_incl_tof[name]:9d} | {b.stage_excl_tof[name]:9d} | {b.stage_max_live[name]:6d} | {rng}")

print("\n=== HOT KERNEL CALLS, TOFFOLIS & EXACT ENTRY LIVE_QUBITS ===")
print(f"{'Kernel':26s} | {'Calls':>5s} | {'Incl Tof':>8s} | {'DeltaQ':>6s} | Entry Live Histogram")
print("-" * 105)
for kname, st in sorted(KERN_STATS.items(), key=lambda kv: -kv[1]["tof"]):
    hist = sorted(st["live"].items())
    hstr = ", ".join(f"{lv}:{c}" for lv, c in hist)
    print(f"{kname:26s} | {st['calls']:5d} | {st['tof']:8d} | {st['peak_delta']:6d} | {hstr}")

print("\n=== ALL CALLSTACKS HITTING PEAK Q = 889 ===")
for path, cnt in b.peak_889_sites.most_common(25):
    print(f"  {cnt:5d} allocs @889: {path}")

print("\n=== NON-IO QUBITS HELD LIVE ACROSS SCAN ===")
print(json.dumps(SCAN_LIVE_INFO, indent=2))

rep = dict(
    peak_q=b.peak_q,
    core_tof=b.tof,
    cond_tof=b.cond_tof,
    projected_total_static=b.tof + 44286,
    stage_incl_tof={k: v for k, v in b.stage_incl_tof.items() if not k.startswith("k:")},
    stage_excl_tof={k: v for k, v in b.stage_excl_tof.items() if not k.startswith("k:")},
    stage_max_live={k: v for k, v in b.stage_max_live.items() if not k.startswith("k:")},
    stage_calls={k: v for k, v in b.stage_calls.items() if not k.startswith("k:")},
    kernels={k: dict(calls=v["calls"], tof=v["tof"], peak_delta=v["peak_delta"], live=dict(v["live"])) for k, v in KERN_STATS.items()},
    peak_889_sites=dict(b.peak_889_sites.most_common(30)),
    scan_live=SCAN_LIVE_INFO,
    seconds=round(time.time() - t0, 1),
)
(ROOT_WS / "stage_profile.json").write_text(json.dumps(rep, indent=2) + "\n")
print(f"\nSaved {ROOT_WS / 'stage_profile.json'} in {time.time()-t0:.1f}s!", flush=True)
