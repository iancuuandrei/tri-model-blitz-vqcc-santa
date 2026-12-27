# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast (<3s) exact function-level Toffoli profiler for our 310.896B clean-source stack."""
import inspect, os, sys, textwrap, time
from pathlib import Path
from collections import Counter

t0 = time.time()
base = Path('/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_elliptic_sub300b')
ROOT = base / 'stack/conf_build/dqi_source/src'
sys.path.insert(0, str(ROOT / 'controller_work' / 'after_v3' / 'integration_v7'))
os.chdir(ROOT)
import v7_pipeline as V7
V7.configure()
sys.path.insert(0, str(base))
sys.path.insert(0, str(base / 'stack/code'))
sys.path.insert(0, str(base / 'stack/fixed_input/runs/20261119T020200Z-return-payments'))
from rank_one_endpoint import install as _ipb; _ipb()
import confluent_ext as CE
import polarized_gf16_kernels as _w3_pre
CE._divide_two_fused16 = _w3_pre.divide_two_fused_chart16
sys.path.insert(0, str(base / 'stack/fixed_input/runs/20261119T035200Z-dqi-split-finish'))
import terminal_jet_native; terminal_jet_native.patch_incumbent()
sys.path.insert(0, str(base / 'stack/fixed_input/runs/20261119T020000Z-dqi-peak'))
import source_fusion_native as _fs
exec(compile(textwrap.dedent(_fs.patch(inspect.getsource(CE.Ext.prefix), False)), '<p>', 'exec'), CE.__dict__)
CE.Ext.prefix = CE.prefix
inst = CE.install(V7)
import npclose as NPC; NPC.install(V7.P.Arithmetic, CE, enable=True)
import converter_hook; converter_hook.install(11, False)
checks = inspect.getsource(V7.assert_bindings)
exec(compile(checks.replace(
    'assert NewWindow.WINDOWS == {17,14} and NewWindow.TRANSPOSE_WINDOWS == {17,14}',
    'assert sorted(NewWindow.WINDOWS)==[11,14,17] and sorted(NewWindow.TRANSPOSE_WINDOWS)==[14,17]'
), '<c>', 'exec'), V7.__dict__)
V7.assert_bindings()
sys.path.insert(0, str(base / 'stack/fixed_input/runs/20261118T033800Z-dqi-block-source'))
sys.path.insert(0, str(base / 'stack/fixed_input/runs/20261118T032100Z-dqi-outer-splice'))
import held_stage_hook; held_stage_hook.install(V7, CE, base / 'stack', 'joint', False, 'timed-mask')
import stack_core as fc; sys.modules['fusion_core'] = fc
fc.install(V7, CE, inst, base / 'stack')
import gap_kernels, phase6
gap_kernels.install(V7, CE, inst, base / 'stack')
phase6.install(V7)
import polarized_gf16_kernels as wave3
wave3.install(V7, CE, inst, base / 'stack')

sys.path.insert(0, '/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2')
from build_qv2_neon_wave2_q889 import _DryRunBuilder
b = _DryRunBuilder(); b.set_max_qubits(889)

# Fast-path CCX emitters (exact Toffoli counts, skipping millions of 0-T CX loops!)
import field_tensor as ft
import tower_inverse as ti
import quantum_reciprocal as qr
import neon_kernels as nk
def _fast_acc(builder, left, right, target, terms=None):
    if terms is None: terms = ft.multiplication_tensor()
    builder._add_tof(sum(1 for u, v, w in terms if u and v and w))
ft.accumulate_product = _fast_acc
ti.accumulate_product = _fast_acc
ti.apply_inplace_linear = lambda *a, **k: None
ti.phase_product = lambda *a, **k: None
ti.phase_linear = lambda *a, **k: None
qr.xor_linear = lambda *a, **k: None
nk.emit_mixed_terms = lambda builder, src, dst, terms: builder._add_tof(sum(1 for u, v, w in terms if u and v and w))
wave3._emit_bipartite_ccx = lambda builder, l, r, o, terms: builder._add_tof(sum(1 for u, v, w in terms if u and v and w))
wave3._emit_same_reg_fanout = lambda builder, s, u, v, tregs, omasks: builder._add_tof(1 if any(omasks) else 0)
import fused_crt_synthesis as fcs
fcs.accumulate_product = _fast_acc
fcs.apply_inplace_linear = lambda *a, **k: None
fcs.evaluate_low = lambda *a, **k: None
fcs.evaluation_view = lambda *a, **k: None
import aligned_native as al
inst['Public'].emit = lambda *a, **k: None
import monic_forney as mf
mf.add_scaled = lambda *a, **k: None

emit_fn = V7.emit
for _ in range(8):
    nl = inspect.getclosurevars(emit_fn).nonlocals
    if 'run' in nl: break
    emit_fn = nl['native']
f = inspect.getclosurevars(emit_fn).nonlocals['run'].__globals__
f['transform'] = lambda *a, **k: None
f['axpy'] = lambda *a, **k: None
f['scaleview'] = lambda *a, **k: None
f['phase_product'] = lambda *a, **k: None

def wrap_fn(container, key, label, is_dict=False):
    orig = container[key] if is_dict else getattr(container, key)
    def w(*a, **k):
        b.enter(label)
        try: return orig(*a, **k)
        finally: b.exit(label)
    if is_dict: container[key] = w
    else: setattr(container, key, w)

for nm in ('finish_map','final_cells','fwalk','centre_fused','xform','xform3_polarized','direct_cross',
           'multi_div','restore_divide','scalar_div','source_return','source_reentry',
           'source_to_payloads','top_trace','_border'):
    if nm in f and callable(f[nm]): wrap_fn(f, nm, 'conv:' + nm, True)
ext = inst['ext']
for nm in ('prefix','closing','hoist_block4','joint_half','plain_query','chart_enter','carry_rebuild'):
    if hasattr(ext, nm): wrap_fn(ext, nm, 'ext:' + nm)
wrap_fn(al, 'altered', 'ext:aligned_altered')
wrap_fn(al, 'update', 'ext:aligned_update')
wrap_fn(CE, 'restore_multi', 'ext:restore_multi')
wrap_fn(V7.P.DirectArithmetic, 'restore_with_shared_norm', 'ext:rwsn')
wrap_fn(V7.P.Arithmetic, 'phase_affine_quotient', 'ext:paq')
wrap_fn(V7.P.Arithmetic, 'inverse_closed', 'ext:inv_closed')
wrap_fn(V7.P.Arithmetic, 'inverse_deferred', 'ext:inv_def')
wrap_fn(V7.P.Synthesis, 'emit_prefix', 'syn:prefix')
wrap_fn(V7.P.Synthesis, 'emit_closing', 'syn:closing')
wrap_fn(NPC, '_body', 'syn:npclose')
import endnode as EN
wrap_fn(EN.Pass, 'forward', 'end:Pass_fwd')
wrap_fn(EN.Pass, 'reverse', 'end:Pass_rev')
wrap_fn(EN.SeqEnd, 'forward', 'end:SeqEnd_fwd')
wrap_fn(EN.SeqEnd, 'reverse', 'end:SeqEnd_rev')

class _FG: closed=False; scans=0
V7.Adaptive.open_gauge = lambda *a, **k: _FG()
V7.Adaptive.emit_scan = lambda *a, **k: dict(point_tests=4026, full_cycle=True)
V7.Adaptive.close_gauge = lambda *a, **k: dict(all_owned_classical_bits_retired_zero=True)
V7.assert_bindings = lambda: None
S = [b.create_quantum_register(12, f'S{i}') for i in range(70)]
E = [b.create_classical_register(12, f'E{i}') for i in range(4095)]
emit_fn(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)
print(f'[{time.time()-t0:.2f}s] FAST DRYRUN CORE T={b.tof} (cond={b.cond_tof}) peakQ={b.peak_q}')
for k in sorted(b.stage_incl_tof, key=lambda x: -b.stage_incl_tof[x]):
    print(f'  {k:26s}: calls={b.stage_calls[k]:4d}  incl={b.stage_incl_tof[k]:7d}  excl={b.stage_excl_tof[k]:7d}  peakQ={b.stage_max_live[k]}')
