"""Exact subroutine-level Toffoli & peak-qubit audit of converter + converter_return (92,141 T)."""
import sys, os
from collections import Counter
from pathlib import Path

BASE = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion")
FUSION = BASE / "fusion"
SRC = FUSION / "conf_build/dqi_source/src"
os.chdir(SRC)
for p in [
    BASE,
    FUSION / "code",
    SRC / "controller_work/after_v3/integration_v7",
    FUSION / "fixed_input/runs/20261118T033800Z-dqi-block-source",
    FUSION / "fixed_input/runs/20261118T032100Z-dqi-outer-splice",
    FUSION / "fixed_input/runs/20261119T035200Z-dqi-split-finish",
]:
    sys.path.insert(0, str(p))

import kickmix as km
import v7_pipeline as V7
V7.configure()
import confluent_ext as CE
inst = CE.install(V7)
import terminal_jet_native
terminal_jet_native.patch_incumbent()
import joint_finish_scope
joint_finish_scope.install(V7, CE, Path("/tmp"))
import held_phase_splice
import inspect
f = inspect.getclosurevars(V7.emit).nonlocals['run'].__globals__
held_phase_splice.change(f, 'timed-mask')
import fusion_core
fusion_core.install(V7, CE, inst, Path("/tmp"))
import converter
converter.install(f, V7, CE, fusion_core.counts)

# Wrap every key function in f with a Toffoli counter!
class CountingBuilder:
    def __init__(self, inner):
        self._b = inner
        self.tof = 0
        self.stack = [("top", 0)]
        self.excl = Counter()
        self.incl = Counter()
        self.calls = Counter()
        self.peak = Counter()
    def __getattr__(self, name):
        attr = getattr(self._b, name)
        if name in ('ccx', 'ccz', 'cswap'):
            def wrapped(*a, **kw):
                # Check if classical-controlled ccz (first arg is classical bit)
                is_q_tof = True
                if name == 'ccz':
                    # km.b vs km.q
                    if not isinstance(a[0], km.q):
                        is_q_tof = False
                if is_q_tof:
                    self.tof += 1
                    self.excl[self.stack[-1][0]] += 1
                    cur_q = self._b.num_allocated_qubits
                    for nm, _ in self.stack:
                        if cur_q > self.peak[nm]:
                            self.peak[nm] = cur_q
                return attr(*a, **kw)
            return wrapped
        return attr
    def enter(self, name):
        self.calls[name] += 1
        self.stack.append((name, self.tof))
    def leave(self, name):
        nm, t0 = self.stack.pop()
        assert nm == name
        self.incl[nm] += (self.tof - t0)

def wrap_fn(scope, key, label=None):
    if key not in scope or not callable(scope[key]): return
    orig = scope[key]
    lbl = label or key
    def wrapped(*a, **kw):
        # find CountingBuilder in args
        cb = next((x for x in a if isinstance(x, CountingBuilder)), None)
        if cb is None:
            return orig(*a, **kw)
        cb.enter(lbl)
        try:
            return orig(*a, **kw)
        finally:
            cb.leave(lbl)
    scope[key] = wrapped

for key in [
    'fwalk', 'xform', 'direct_cross', 'centre_fused', 'final_cells',
    'scalar_div', '_border', 'multi_div', 'restore_divide',
    'source_return', 'source_reentry', 'source_to_payloads',
    'top_trace', 'jet_prefix', 'mul_keep', 'xor_product'
]:
    wrap_fn(f, key)

# Also wrap O.divide_deferred, O.restore_with_shared_norm, CE.restore_multi
O = f['O']
for mname in ('divide_deferred', 'restore_with_shared_norm'):
    orig = getattr(O, mname)
    def make_w(fn, nm):
        def w(*a, **kw):
            cb = next((x for x in a if isinstance(x, CountingBuilder)), None)
            if cb is None: return fn(*a, **kw)
            cb.enter(nm)
            try: return fn(*a, **kw)
            finally: cb.leave(nm)
        return w
    setattr(O, mname, make_w(orig, 'O.' + mname))

orig_rm = CE.restore_multi
def w_rm(*a, **kw):
    cb = next((x for x in a if isinstance(x, CountingBuilder)), None)
    if cb is None: return orig_rm(*a, **kw)
    cb.enter('CE.restore_multi')
    try: return orig_rm(*a, **kw)
    finally: cb.leave('CE.restore_multi')
CE.restore_multi = w_rm

raw_b = km.CircuitBuilder()
raw_b.set_max_qubits(889)
cb = CountingBuilder(raw_b)
n = 17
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
print(f"TOTAL: fwd={t_fwd}, rev={t_tot - t_fwd}, total_counted={t_tot}, kickmix_static_T={st.num_toffoli_like}, Q={circ.num_qubits}")
print("\n=== SUBROUTINE INCLUSIVE / EXCLUSIVE TOFFOLIS ===")
for k, v in cb.incl.most_common():
    print(f"  {k:30s}: calls={cb.calls[k]:5d}  incl={v:7d}  excl={cb.excl[k]:7d}  peakQ={cb.peak[k]}")
print("\n=== EXCLUSIVE ONLY ===")
for k, v in cb.excl.most_common():
    print(f"  {k:30s}: excl={v:7d}")
print("fusion counts:", dict(fusion_core.counts))
