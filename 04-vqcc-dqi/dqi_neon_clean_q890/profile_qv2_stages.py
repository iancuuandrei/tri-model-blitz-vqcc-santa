# SPDX-License-Identifier: Apache-2.0
"""Fast (~45-60s) exact per-stage Toffoli & peak-qubit profiler of our clean-source QV2 m4 stack.
Uses our private clean_src/ (NEVER touches /tmp/conf_build!) and skips the 40M-op classical
selector (exact scan = 4026*11 = 44,286 static) so the full quantum circuit emits in ~40s
and every stage + primitive is timed, Toffoli-counted, and peak-qubit-profiled!
"""
import collections, inspect, json, os, shutil, sys, textwrap, time, types, zipfile
from pathlib import Path
import numpy as np

ROOT_WS = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890")
FAST_TMP = Path("/tmp/neon_q890_run")
if not (FAST_TMP / "clean_src/syed_v12").exists():
    FAST_TMP.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ROOT_WS / "clean_src_bundle.zip") as z:
        z.extractall(FAST_TMP)
    print("Unzipped clean_src_bundle.zip to RAMdisk!", flush=True)
CLEAN = FAST_TMP / "clean_src"
SYED_SRC = CLEAN / "syed_v12/dqi_source/src"
QV2 = CLEAN / "qv2_overlay"
RUNS = QV2 / "runs"
TOOLS_QHDL = FAST_TMP / "qhdl_scripts"

OUT = FAST_TMP / "profile_out"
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

t0 = time.time()

# 1. Configure Syed v12 v7_pipeline from private clean_src/
sys.path.insert(0, str(SYED_SRC / "controller_work/after_v3/integration_v7"))
os.chdir(SYED_SRC)
import v7_pipeline as V7
V7.configure()

# 2. Apply exact QV2 m4 source patches to our private CODE/ copy
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(W_PEAK))
sys.path.insert(0, str(W_RET))
sys.path.insert(0, str(W_SPLIT))
sys.path.insert(0, str(W_BLOCK))
sys.path.insert(0, str(W_OUTER))
sys.path.insert(0, str(W_BEZ))

# 2a. Patch CODE/confluent_ext.py exactly as build_seed_repair + build_carry + aligned_native
ec = CODE / "confluent_ext.py"
s = ec.read_text()
import norm_zero_payment
s = norm_zero_payment.patch(s, False, False)
witness = "        Tail.zero_xor(b, heads[sl + 1], z)"
assert s.count(witness) == 1
s = s.replace(witness, witness + "\n        import ripple_mask_handoff as _rm;_rm.pay(b,sl+1,z)")
s = s.replace("FIRST_TEST = 19", "FIRST_TEST = 17")
s = s.replace("RIPPLE_SLOTS = tuple(range(31, 16, -2))", "RIPPLE_SLOTS = tuple(range(31, 14, -2))")
old_div = "divide_two(self.Original, b, W1, carry, W2)"
old_rc = "restore_multi(self.Original, b, W1, [(carry, rec['d1'][a]), (W2, rec['d2'][a])], nxt, nrec)"
assert s.count(old_div) == 1 and s.count(old_rc) == 1
s = s.replace(old_div, "(flip_payment.forward if a<=15 else divide_two)(self.Original, b, W1, carry, W2)")
s = s.replace(old_rc, "if a<=15:flip_payment.reverse(self.Original, b, W1, [(carry, rec['d1'][a]), (W2, rec['d2'][a])], nxt, nrec,negative=False)\n            else:" + old_rc)
s += f"\nsys.path.insert(0,{str(W_RET)!r})\nimport carry_flip as flip_payment\n"

# Reciprocal scalar handoffs (143 + 15 = 158)
scalar_txt = (W_OUTER / "held_scalar_handoffs.py").read_text()
anchor = "        assert not waiting and sorted(charges)==sorted(origin) and (nphase,ninverse)==(49,143)"
assert scalar_txt.count(anchor) == 1
scalar_txt = scalar_txt.replace(anchor, "        assert not waiting and sorted(charges)==sorted(origin) and (nphase,ninverse)==(49,158)")
target_sc = CODE / "reciprocal_scalar_handoffs.py"
target_sc.write_text(scalar_txt)
s += f"import types as _types\n_rmod=_types.ModuleType('held_scalar_handoffs')\nexec(compile(open({str(target_sc)!r}).read(),{str(target_sc)!r},'exec'),_rmod.__dict__)\nsys.modules['held_scalar_handoffs']=_rmod\n"

from rank_one_endpoint import install as _install_projected_boundary
_install_projected_boundary()
from aligned_native import patch as _ap
s = _ap(s, (7, 8, 9, 10, 11, 12, 13, 14, 15, 16), str(W_RET / "minorcircuit_22187.json"))
ec.write_text(s)

# 2b. Apply run_narrow.py's exact clean patches to CODE/ (takeover endnode + multi_qphase + consume_units + fuse_phase)
W_TAKE = RUNS / "20261117T055000Z-dqi-takeover"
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
    es = es.replace(f"pinv(b, {name}, mret); b.free(mret)", f"pass")
    es = es.replace(f"multi_qphase.emit(b, {name}, list(zip(ws, retained)))", f"multi_qphase.emit(b, {name}, list(zip(ws, retained)), mret)")
(CODE / "endnode.py").write_text(es)

import symmetric_debts
symmetric_debts.fix(CODE / "endnode.py", False)
import terminal_guard
terminal_guard.patch(CODE / "endnode.py")

import confluent_ext as CE
import terminal_jet_native
terminal_jet_native.patch_incumbent()
import source_fusion_native as _fused_source
_native_prefix = textwrap.dedent(_fused_source.patch(inspect.getsource(CE.Ext.prefix), False))
exec(compile(_native_prefix, "<fused_raw_syndrome>", "exec"), CE.__dict__)
CE.Ext.prefix = CE.prefix

inst = CE.install(V7)
import npclose as NPC
NPC.install(V7.P.Arithmetic, CE, enable=True)

import converter_hook
converter_hook.install(11, False)
checks = inspect.getsource(V7.assert_bindings)
exec(compile(checks.replace(
    "assert NewWindow.WINDOWS == {17,14} and NewWindow.TRANSPOSE_WINDOWS == {17,14}",
    "assert sorted(NewWindow.WINDOWS)==[11,14,17] and sorted(NewWindow.TRANSPOSE_WINDOWS)==[14,17]"
), "<narrow_conv>", "exec"), V7.__dict__)
V7.assert_bindings()

import held_stage_hook
# Instrument fusion_hook's scope functions with b.info_tag!
held_stage_hook.install(V7, CE, OUT, "joint", False, "timed-mask")
import held_scalar_handoffs
verify_handoffs = held_scalar_handoffs.install(V7, OUT, False, False, True)

# 3. Instrument stages with INFO_TAG AND record call counts of hot primitives!
# Note: V7.assert_bindings() already passed above; bypass repeat identity checks during instrumentation.
V7.assert_bindings = lambda: None

import kickmix as km
b = km.CircuitBuilder()
b.set_max_qubits(889)

COUNTS = collections.Counter()

def tag_fn(obj, attr, label):
    orig = getattr(obj, attr)
    def wrapped(*args, **kw):
        COUNTS[label] += 1
        b.info_tag(f"@enter:{label}")
        r = orig(*args, **kw)
        b.info_tag(f"@exit:{label}")
        return r
    setattr(obj, attr, wrapped)

# Also tag finish_map / final_cells / fwalk / direct_cross / centre_fused / xform inside V7.emit closure!
# Grab the `run` function from V7.emit's closure!
_run_cell = None
for name, cell in zip(V7.emit.__code__.co_freevars, V7.emit.__closure__):
    if name == "run":
        _run_cell = cell
        break
assert _run_cell is not None
_scope = _run_cell.cell_contents.__globals__
for fn_name in ("finish_map", "final_cells", "fwalk", "direct_cross", "centre_fused", "xform", "multi_div", "restore_divide", "scalar_div", "top_trace", "source_return", "source_reentry", "source_to_payloads"):
    if fn_name in _scope and callable(_scope[fn_name]):
        orig_f = _scope[fn_name]
        def _make_tag(orig_f, lbl):
            def _w(*args, **kw):
                COUNTS[lbl] += 1
                b.info_tag(f"@enter:{lbl}")
                r = orig_f(*args, **kw)
                b.info_tag(f"@exit:{lbl}")
                return r
            return _w
        _scope[fn_name] = _make_tag(orig_f, "fin:" + fn_name)
_run_cell.cell_contents = _scope["finish_map"]

ext = inst["ext"]
tag_fn(ext, "prefix", "extract_fwd")
tag_fn(ext, "hoist_block4", "hoist_block")
tag_fn(ext, "closing", "extract_ret")
tag_fn(V7, "emit_key_prefix", "key_fwd")
tag_fn(V7, "emit_key_closing", "key_ret")
tag_fn(V7.P.Synthesis, "emit_prefix", "synth_step_fwd")
tag_fn(V7.P.Synthesis, "emit_closing", "synth_step_ret")
# Also tag endnode forward/reverse!
import endnode as EN
tag_fn(EN.SeqEnd, "forward", "endnode_fwd")
tag_fn(EN.SeqEnd, "reverse", "endnode_ret")

# Count key kernel calls without adding huge numbers of tags (just counter!)
def count_only(obj, attr, label):
    orig = getattr(obj, attr)
    def wrapped(*args, **kw):
        COUNTS[label] += 1
        return orig(*args, **kw)
    setattr(obj, attr, wrapped)

count_only(V7.P.Arithmetic, "inverse_deferred", "kern:gf24_inv_deferred")
count_only(V7.P.Arithmetic, "inverse_closed", "kern:gf24_inv_closed")
count_only(V7.P.Arithmetic, "emit_closing", "kern:npclose_emit_closing")
count_only(V7.P.Arithmetic, "phase_affine_quotient", "kern:phase_affine_quotient")
count_only(V7.P.DirectArithmetic.A.Prior, "inverse_twelve_deferred", "kern:inv12_deferred")
count_only(V7.P.DirectArithmetic.A.Prior, "inverse_six_deferred", "kern:inv6_deferred")
count_only(V7.P.DirectArithmetic.Phase12, "phase_inverse_twelve_polynomial", "kern:phase_inv12")
import compact_inverse22
count_only(compact_inverse22, "compact_inverse_twelve", "kern:compact_inv12")

# Stub out classical Adaptive open_gauge / emit_scan / close_gauge (40M classical ops!)
class _FakeGauge:
    closed = False
    scans = 0
def _stub_open(builder, syndromes, masks, stage=lambda _: None):
    return _FakeGauge()
def _stub_scan(builder, D, N, masks, gauge, positions=4095, stage=lambda _: None):
    builder.info_tag("@enter:scan_stub")
    COUNTS["scan_live_qubits_at_entry"] = builder.num_allocated_qubits
    gauge.scans += 1
    builder.info_tag("@exit:scan_stub")
    return dict(point_tests=4026, full_cycle=True)
def _stub_close(builder, masks, gauge, stage=lambda _: None):
    gauge.closed = True
    return dict(all_owned_classical_bits_retired_zero=True)
V7.Adaptive.open_gauge = _stub_open
V7.Adaptive.emit_scan = _stub_scan
V7.Adaptive.close_gauge = _stub_close

S = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]

print(f"[{time.time()-t0:.1f}s] Emitting tagged quantum core (skipping classical scan)...", flush=True)
V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)
verify_handoffs()
assert b.num_allocated_qubits == 840, b.num_allocated_qubits
circ = b.finish_circuit()
kmb_path = OUT / "quantum_core_tagged.kmb"
circ.to_file(str(kmb_path), format="kmb")
st = circ.operation_statistics()
print(f"[{time.time()-t0:.1f}s] Built quantum core: Q={circ.num_qubits}, Tof={st.num_toffoli_like}, ops={len(circ)}", flush=True)
print(f"  + Full scan (4026*11=44,286 static) => projected total static = {st.num_toffoli_like + 44286} (vs 333,740 exact!)", flush=True)

# 4. Analyze exact per-stage Toffolis and peak live qubits using manwithacat-tools qhdl_kmb + qhdl_lifetime_allocator!
sys.path.insert(0, str(TOOLS_QHDL))
import qhdl_kmb as K
import qhdl_lifetime_allocator as A

k = K.read(str(kmb_path))
t = np.asarray(k.op_types)
TOFF_MASK = np.isin(t, [0x30, 0x31, 0x32, 0xB0, 0xB1, 0xB2])
tag_ops = np.flatnonzero(t == K.INFO_TAG)
tags = k.info_tags()

# Compute exact live profile
is_reset, _ = A.reset_ops(k)
ops_ref, qs_ref, order_ref, _ = A.references(k)
iv = A.build_intervals(k, ops_ref, qs_ref, order_ref, is_reset)
regs = A.register_qubits(k)
prof = A.live_profile(iv, len(t), regs)

# Walk tag stack to compute inclusive & exclusive Toffolis and peak live qubits per region!
stack = []
excl_tof = collections.Counter()
incl_tof = collections.Counter()
max_live = collections.Counter()
prev_op = 0

tof_cumsum = np.concatenate([[0], np.cumsum(TOFF_MASK, dtype=np.int64)])

for op_idx, txt in zip(tag_ops.tolist(), tags):
    dt = int(tof_cumsum[op_idx] - tof_cumsum[prev_op])
    ml = int(prof[prev_op:op_idx].max()) if op_idx > prev_op else 0
    if stack:
        excl_tof[stack[-1]] += dt
        for name in set(stack):
            incl_tof[name] += dt
            if ml > max_live[name]:
                max_live[name] = ml
    else:
        excl_tof["(top)"] += dt
    prev_op = op_idx
    kind, _, name = txt.partition(":")
    if kind == "@enter":
        stack.append(name)
    elif kind == "@exit":
        assert stack and stack[-1] == name
        stack.pop()

print("\n=== EXACT STAGE-BY-STAGE TOFFOLI & PEAK-QUBIT PROFILE ===")
print(f"{'Stage':28s} | {'Calls':>6s} | {'Incl Tof':>10s} | {'Excl Tof':>10s} | {'Peak Q':>6s}")
print("-" * 72)
for name in sorted(incl_tof, key=lambda x: -incl_tof[x]):
    print(f"{name:28s} | {COUNTS[name]:6d} | {incl_tof[name]:10d} | {excl_tof[name]:10d} | {max_live[name]:6d}")
print(f"{'(top/untagged)':28s} | {'-':>6s} | {excl_tof['(top)']:10d} | {excl_tof['(top)']:10d} | {int(prof.max()):6d}")

print("\n=== HOT KERNEL CALL COUNTS ===")
for name, cnt in sorted(COUNTS.items()):
    if name.startswith("kern:") or name.startswith("scan_"):
        print(f"  {name:34s}: {cnt}")

# Also inspect peak ops == 889!
peak = int(prof.max())
at_peak = np.flatnonzero(prof == peak)
print(f"\n=== PEAK QUBITS = {peak} ({len(at_peak)} ops at peak) ===")
# Map peak ops to region
starts = np.array([0] + tag_ops.tolist(), dtype=np.int64)
st_stack = []
paths = ["(top)"]
for txt in tags:
    kind, _, name = txt.partition(":")
    if kind == "@enter": st_stack.append(name)
    elif kind == "@exit": st_stack.pop()
    paths.append("/".join(st_stack) or "(top)")
peak_regions = collections.Counter(paths[int(np.searchsorted(starts, op, "right")) - 1] for op in at_peak.tolist())
for reg, cnt in peak_regions.most_common(20):
    print(f"  {cnt:8d} peak ops in: {reg}")

rep = dict(
    num_qubits=int(circ.num_qubits),
    lifetime_peak=peak,
    quantum_core_toffolis=int(st.num_toffoli_like),
    projected_total_static=int(st.num_toffoli_like + 44286),
    incl_tof=dict(incl_tof),
    excl_tof=dict(excl_tof),
    max_live=dict(max_live),
    counts=dict(COUNTS),
    peak_regions=dict(peak_regions),
    seconds=round(time.time() - t0, 1),
)
(ROOT_WS / "stage_profile.json").write_text(json.dumps(rep, indent=2) + "\n")
print(f"\nSaved exact profile to {ROOT_WS / 'stage_profile.json'} in {time.time()-t0:.1f}s!")
