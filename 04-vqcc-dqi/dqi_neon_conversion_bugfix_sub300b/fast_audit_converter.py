# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast (<2s) exact Toffoli & peak-Q profiler for converter + extract + synthesis + terminal."""
import collections, inspect, os, sys, time
from pathlib import Path
import kickmix as km

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
SRC = BUILD / "conf_build/dqi_source/src"
RUNS = BUILD / "fixed_input/runs"

sys.path[:0] = [
    str(ROOT),
    str(BUILD / "code"),
    str(SRC / "controller_work/after_v3/integration_v7"),
    str(RUNS / "20261118T033800Z-dqi-block-source"),
    str(RUNS / "20261118T032100Z-dqi-outer-splice"),
    str(RUNS / "20261119T035200Z-dqi-split-finish"),
    str(RUNS / "20261119T020200Z-return-payments"),
    str(RUNS / "20261119T020000Z-dqi-peak"),
]

import source_cache
close_sc = source_cache.activate(SRC)
os.chdir(SRC)
import v7_pipeline as V7
V7.configure()
close_sc()

import confluent_ext as CE
import rank_one_endpoint
rank_one_endpoint.install()
inst = CE.install(V7)
import npclose as NPC
NPC.install(V7.P.Arithmetic, CE, enable=True)
import carry_flip
import terminal_jet_native
terminal_jet_native.patch_incumbent()
import joint_finish_scope
joint_finish_scope.install(V7, CE, BUILD)
f = inspect.getclosurevars(V7.emit).nonlocals["run"].__globals__
import held_phase_splice
held_phase_splice.change(f, "timed-mask")
import neon_stack_core
neon_stack_core.install(V7, CE, inst, BUILD)

_QTYPE = type(km.q(0))
_BTYPE = type(km.b(0))

class FastDry:
    def __init__(self, max_q=889):
        self._max_q = max_q
        self._next_q = 0; self._free_q = []; self._live_q = set()
        self._next_b = 0; self._free_b = []
        self.tof = 0; self.peak_q = 0
        self.stack = [("root", 0)]
        self.incl = collections.Counter()
        self.excl = collections.Counter()
        self.calls = collections.Counter()
        self.peak = collections.Counter()
    @property
    def num_allocated_qubits(self): return len(self._live_q)
    def set_max_qubits(self, n): self._max_q = n
    def _alloc_q(self):
        qid = self._free_q.pop() if self._free_q else self._next_q
        if qid == self._next_q: self._next_q += 1
        self._live_q.add(qid); return km.q(qid)
    def _note(self):
        n = len(self._live_q)
        if n > self.peak_q: self.peak_q = n
        for nm, _ in self.stack:
            if n > self.peak[nm]: self.peak[nm] = n
    def create_quantum_register(self, n, name):
        a = km.array([self._alloc_q() for _ in range(n)]); self._note(); return a
    def create_classical_register(self, n, name):
        out = [km.b(self._next_b + i) for i in range(n)]; self._next_b += n; return km.array(out)
    def alloc_qubits(self, n):
        a = km.array([self._alloc_q() for _ in range(n)])
        if len(self._live_q) > self._max_q:
            raise ValueError(f"Q>{self._max_q}: {len(self._live_q)} at {[x[0] for x in self.stack]}")
        self._note(); return a
    def alloc_bits(self, n):
        out = []
        for _ in range(n):
            if self._free_b: out.append(km.b(self._free_b.pop()))
            else: out.append(km.b(self._next_b)); self._next_b += 1
        return km.array(out)
    def free(self, items):
        if isinstance(items, (_QTYPE, _BTYPE)): items = [items]
        for x in items:
            if isinstance(x, _QTYPE): self._live_q.remove(x.id); self._free_q.append(x.id)
            elif isinstance(x, _BTYPE): self._free_b.append(x.id)
    def _is_q(self, a):
        if isinstance(a, _QTYPE): return True
        if isinstance(a, (_BTYPE, bool, int)): return False
        return len(a) > 0 and isinstance(a[0], _QTYPE)
    def _cnt(self, a): return 1 if isinstance(a, (_QTYPE, _BTYPE, bool, int)) else len(a)
    def _add(self, c):
        self.tof += c; self.excl[self.stack[-1][0]] += c
    def ccx(self, a, b, c):
        if self._is_q(a) and self._is_q(b) and self._is_q(c): self._add(self._cnt(c))
    def ccz(self, a, b, c):
        if self._is_q(a) and self._is_q(b) and self._is_q(c): self._add(self._cnt(c))
    def init_and(self, a, b, c):
        if self._is_q(a) and self._is_q(b) and self._is_q(c): self._add(self._cnt(c))
    def cswap(self, c, a, b):
        if self._is_q(c): self._add(self._cnt(a))
    def del_and(self, *a, **k): pass
    def cx(self, *a, **k): pass
    def cz(self, *a, **k): pass
    def x(self, *a, **k): pass
    def z(self, *a, **k): pass
    def h(self, *a, **k): pass
    def neg(self, *a, **k): pass
    def hmr(self, *a, **k): pass
    def mr(self, *a, **k): pass
    def m(self, *a, **k): pass
    def r(self, *a, **k): pass
    def swap(self, *a, **k): pass
    def bit_store(self, *a, **k): pass
    def info_tag(self, *a, **k): pass
    def push_condition(self, *a, **k): pass
    def pop_condition(self, *a, **k): pass
    def enter(self, nm): self.calls[nm] += 1; self.stack.append((nm, self.tof))
    def leave(self, nm):
        n0, t0 = self.stack.pop(); assert n0 == nm; self.incl[nm] += (self.tof - t0)

def wrap_dict(d, key, label=None):
    if key not in d or not callable(d[key]): return
    orig = d[key]; lbl = label or key
    def w(*a, **kw):
        cb = next((x for x in a if isinstance(x, FastDry)), None)
        if cb is None: return orig(*a, **kw)
        cb.enter(lbl)
        try: return orig(*a, **kw)
        finally: cb.leave(lbl)
    d[key] = w

def wrap_attr(obj, attr, label):
    orig = getattr(obj, attr)
    def w(*a, **kw):
        cb = next((x for x in a if isinstance(x, FastDry)), None)
        if cb is None: return orig(*a, **kw)
        cb.enter(label)
        try: return orig(*a, **kw)
        finally: cb.leave(label)
    setattr(obj, attr, w)

for k in ['fwalk', 'xform', 'direct_cross', 'centre_fused', 'final_cells',
          'scalar_div', '_border', 'multi_div', 'restore_divide',
          'source_return', 'source_reentry', 'source_to_payloads',
          'top_trace', 'jet_prefix', 'mul_keep', 'xor_product']:
    wrap_dict(f, k)

O = f['O']
wrap_attr(O, 'divide_deferred', 'O.divide_deferred')
wrap_attr(O, 'restore_with_shared_norm', 'O.restore_with_shared_norm')
wrap_attr(O.Phase12, 'phase_inverse_twelve_polynomial', 'Phase12.phase_inv12')
wrap_attr(CE, 'restore_multi', 'CE.restore_multi')

# Run exact finish_map fwd + rev
t0 = time.monotonic()
cb = FastDry(889)
D = [cb.create_quantum_register(12, f'D{i}') for i in range(36)]
N = [cb.create_quantum_register(12, f'N{i}') for i in range(35)]
sp = cb.create_quantum_register(865 - 12 * 71, 'sp')
masks = [cb.create_classical_register(12, f'm{i}') for i in range(35)]

cb.enter('CONV_FWD')
rec = f['finish_map'](cb, D, N)
cb.leave('CONV_FWD')
t_fwd = cb.tof
for w, m in zip(N, masks): cb.cz(w, m)
cb.enter('CONV_REV')
f['finish_map'](cb, D, N, True, rec)
cb.leave('CONV_REV')
t_tot = cb.tof
print(f"Elapsed {time.monotonic()-t0:.2f}s | Q={cb.peak_q} | fwd={t_fwd} | rev={t_tot-t_fwd} | total={t_tot}")
print("\n=== INCLUSIVE / EXCLUSIVE CONVERTER BREAKDOWN ===")
for k, v in cb.incl.most_common():
    print(f"  {k:28s}: calls={cb.calls[k]:5d}  incl={v:7d}  excl={cb.excl[k]:7d}  peakQ={cb.peak[k]}")
