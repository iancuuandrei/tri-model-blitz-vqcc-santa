"""Ultra-fast ext4 unzip from source.zip (~1s!) + exact converter subroutine Toffoli breakdown."""
import os, sys, zipfile, time, inspect, shutil
from collections import Counter
from pathlib import Path

t0 = time.monotonic()
WORK = Path("/tmp/dqi_neon_fast")
ZIP_P = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion/source.zip")
if not (WORK / "04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion/fusion/code").exists():
    if WORK.exists(): shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    with zipfile.ZipFile(ZIP_P) as z:
        z.extractall(WORK)
    print(f"[unzip] extracted source.zip in {time.monotonic()-t0:.2f}s", flush=True)
    BASE = WORK / "04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion"
    # Copy official kickmix.so and verify_submission_dqi.py (only 2 files!)
    off_src = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official")
    off_dst = WORK / "04-google-quantum-vqcc/data/official"
    for rel in ("kickmix/kickmix.so", "verifiers/dqi/verify_submission_dqi.py"):
        (off_dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(off_src / rel, off_dst / rel)
    # Run prepare.py fusion --early on local ext4!
    sys.path.insert(0, str(BASE))
    import prepare
    prepare.prepare("fusion", early=True)
    # bootstrap.py runs with argv[1] = fusion
    old_argv = sys.argv
    sys.argv = [str(BASE / "bootstrap.py"), "fusion"]
    os.chdir(BASE)
    exec(compile((BASE / "bootstrap.py").read_text(), str(BASE / "bootstrap.py"), "exec"), {"__name__": "__main__", "__file__": str(BASE / "bootstrap.py")})
    sys.argv = old_argv
    print(f"[prepare+bootstrap] done in {time.monotonic()-t0:.2f}s", flush=True)

BASE = WORK / "04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion"
FUSION = BASE / "fusion"
SRC = FUSION / "conf_build/dqi_source/src"
os.chdir(SRC)
paths = [
    BASE,
    FUSION / "code",
    SRC / "controller_work/after_v3/integration_v7",
    FUSION / "fixed_input/runs/20261118T033800Z-dqi-block-source",
    FUSION / "fixed_input/runs/20261118T032100Z-dqi-outer-splice",
    FUSION / "fixed_input/runs/20261119T035200Z-dqi-split-finish",
    FUSION / "fixed_input/runs/20261119T020200Z-return-payments",
    FUSION / "fixed_input/runs/20261119T020000Z-dqi-peak",
    *sorted((FUSION / "fixed_input/runs").glob("*")),
    FUSION / "fixed_input/tools/dqi_pair_v12",
]
for p in reversed(paths):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import source_cache
close_sources = source_cache.activate(SRC)
import kickmix as km
import v7_pipeline as V7
V7.configure()
close_sources()
sys.path.insert(0, str(BASE))
sys.modules.pop('multi_qphase', None)
print(f"[v7 configured] in {time.monotonic()-t0:.2f}s", flush=True)

from rank_one_endpoint import install as _install_pb
_install_pb()
import confluent_ext as CE
import terminal_jet_native
terminal_jet_native.patch_incumbent()
inst = CE.install(V7)
import npclose as NPC
NPC.install(V7.P.Arithmetic, CE, enable=True)
import converter_hook
converter_hook.install(11, False)
import held_stage_hook
held_stage_hook.install(V7, CE, FUSION, 'joint', False, 'timed-mask')
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(FUSION / "code"))
sys.modules.pop('multi_qphase', None)
import multi_qphase as _mqp
assert len(inspect.signature(_mqp.emit).parameters) == 4, (_mqp.__file__, inspect.signature(_mqp.emit))
import fusion_core
fusion_core.install(V7, CE, inst, FUSION)
f = inspect.getclosurevars(V7.emit).nonlocals['run'].__globals__
import converter as CONV_MOD
import neon_kernels as NEON_MOD
import nested_norm_inverse as NNI_MOD
import phase_inverse12 as P12_MOD

class Meter:
    def __init__(self, inner):
        self._b = inner
        self.tof = 0
        self.stack = [("top", 0)]
        self.excl = Counter()
        self.incl = Counter()
        self.calls = Counter()
        self.peak = Counter()
        # Bind hot zero-T methods directly for C-speed dispatch (10M+ CNOTs!)
        for m in ('cx', 'x', 'z', 'h', 'cz', 'swap', 'hmr', 'free', 'alloc_qubits',
                  'alloc_bits', 'bit_store', 'bit_xor', 'create_quantum_register',
                  'create_classical_register', 'info_tag', 'set_max_qubits'):
            if hasattr(inner, m):
                setattr(self, m, getattr(inner, m))
        _ccx = inner.ccx
        _ccz = inner.ccz
        _cswap = inner.cswap
        def _record():
            self.tof += 1
            self.excl[self.stack[-1][0]] += 1
            cur_q = inner.num_allocated_qubits
            for nm, _ in self.stack:
                if cur_q > self.peak[nm]:
                    self.peak[nm] = cur_q
        def ccx(*a, **kw):
            _record(); return _ccx(*a, **kw)
        def cswap(*a, **kw):
            _record(); return _cswap(*a, **kw)
        def ccz(*a, **kw):
            if isinstance(a[0], km.q):
                _record()
            return _ccz(*a, **kw)
        self.ccx = ccx
        self.ccz = ccz
        self.cswap = cswap
    @property
    def num_allocated_qubits(self):
        return self._b.num_allocated_qubits
    def __getattr__(self, name):
        return getattr(self._b, name)
    def enter(self, name):
        self.calls[name] += 1
        self.stack.append((name, self.tof))
    def leave(self, name):
        nm, t_start = self.stack.pop()
        assert nm == name
        self.incl[nm] += (self.tof - t_start)

def wrap_in_dict(d, key, label=None):
    if key not in d or not callable(d[key]): return
    orig = d[key]
    lbl = label or key
    def w(*a, **kw):
        cb = next((x for x in a if isinstance(x, Meter)), None)
        if cb is None: return orig(*a, **kw)
        cb.enter(lbl)
        try: return orig(*a, **kw)
        finally: cb.leave(lbl)
    d[key] = w

def wrap_attr(obj, attr, label):
    orig = getattr(obj, attr)
    def w(*a, **kw):
        cb = next((x for x in a if isinstance(x, Meter)), None)
        if cb is None: return orig(*a, **kw)
        cb.enter(label)
        try: return orig(*a, **kw)
        finally: cb.leave(label)
    setattr(obj, attr, w)

for key in [
    'fwalk', 'xform', 'direct_cross', 'centre_fused', 'final_cells',
    'scalar_div', '_border', 'multi_div', 'restore_divide',
    'source_return', 'source_reentry', 'source_to_payloads',
    'top_trace', 'jet_prefix', 'mul_keep', 'xor_product', 'apply_row'
]:
    wrap_in_dict(f, key)

O = f['O']
wrap_attr(O, 'divide_deferred', 'O.divide_deferred')
wrap_attr(O, 'restore_with_shared_norm', 'O.restore_with_shared_norm')
wrap_attr(O, '_adjoint_consume', 'O._adjoint_consume')
wrap_attr(O, '_consume_halves', 'O._consume_halves')
wrap_attr(O, '_inverse_norm', 'O._inverse_norm')
wrap_attr(O.A, 'product', 'O.A.product')
wrap_attr(O.A, 'emit_prefix', 'O.A.emit_prefix')
wrap_attr(CE, 'restore_multi', 'CE.restore_multi')
wrap_attr(CE, 'quotient_phase_multi', 'CE.quotient_phase_multi')
wrap_attr(CONV_MOD, 'reverse_pair', 'converter.reverse_pair')
wrap_attr(NEON_MOD, 'compact_inverse_twelve_61', 'neon.ci61')
wrap_attr(NEON_MOD, 'inverse_twelve_deferred_61', 'neon.inv12_def61')
wrap_attr(NEON_MOD, 'pair70_multi_scalar', 'neon.pair70_multi')
wrap_attr(NNI_MOD, 'inverse_twelve_deferred', 'nni.inv12_def')
wrap_attr(NNI_MOD, 'inverse_six_deferred', 'nni.inv6_def')
wrap_attr(P12_MOD, 'phase_inverse_twelve_polynomial', 'phase_inv12')

raw_b = km.CircuitBuilder()
raw_b.set_max_qubits(889)
cb = Meter(raw_b)
D = [cb.create_quantum_register(12, f'D{i}') for i in range(36)]
N = [cb.create_quantum_register(12, f'N{i}') for i in range(35)]
sp = cb.create_quantum_register(865 - 12 * 71, 'occupied')
masks = [cb.create_classical_register(12, f'm{i}') for i in range(35)]

cb.enter('CONVERTER_FWD')
rec = f['finish_map'](cb, D, N)
cb.leave('CONVERTER_FWD')
t_fwd = cb.tof
for w, m in zip(N, masks):
    cb.cz(w, m)
cb.enter('CONVERTER_REV')
f['finish_map'](cb, D, N, True, rec)
cb.leave('CONVERTER_REV')
t_tot = cb.tof
circ = raw_b.finish_circuit()
st = circ.operation_statistics()
print(f"\n=== CONVERTER EXACT AUDIT (elapsed {time.monotonic()-t0:.2f}s) ===", flush=True)
print(f"fwd={t_fwd}, rev={t_tot - t_fwd}, total={t_tot}, km_T={st.num_toffoli_like}, Q={circ.num_qubits}", flush=True)
print(f"\n{'SUBROUTINE':30s} {'CALLS':>6s} {'INCL_T':>8s} {'EXCL_T':>8s} {'PEAK_Q':>7s}")
for k, v in cb.incl.most_common():
    print(f"{k:30s} {cb.calls[k]:6d} {v:8d} {cb.excl[k]:8d} {cb.peak[k]:7d}")
print("\nfusion_core.counts:", dict(fusion_core.counts), flush=True)
