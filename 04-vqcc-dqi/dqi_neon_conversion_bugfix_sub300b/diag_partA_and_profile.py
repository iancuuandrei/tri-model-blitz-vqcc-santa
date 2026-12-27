# SPDX-License-Identifier: Apache-2.0
"""Fast Part A failure-mode census + Part B exact subroutine Toffoli profiler."""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
ASTRA = PROJ / "sota_strike/dqi_astra_q889_grand_fusion"
OPUS = PROJ / "sota_strike/dqi_opus55_alg_sub300b"
OUT = PROJ / "sota_strike/dqi_neon_conversion_bugfix_sub300b"

sys.path[:0] = [
    str(ASTRA / "fusion/conf_build/dqi_source/src/pro1_controller_bundle/1_task/official"),
    str(ASTRA / "fusion/conf_build/dqi_source/src/pro1_controller_bundle/1_task/verifiers"),
    str(ASTRA / "fusion/conf_build/dqi_source/src/controller_work/after_v3/integration_v7"),
    str(ASTRA / "fusion/code"),
    str(ASTRA / "fusion/fixed_input/runs/20261118T033800Z-dqi-block-source"),
    str(ASTRA / "fusion/fixed_input/runs/20261118T032100Z-dqi-outer-splice"),
    str(ASTRA / "fusion/fixed_input/runs/20261119T035200Z-dqi-split-finish"),
    str(ASTRA / "fusion/fixed_input/runs/20261119T020200Z-return-payments"),
    str(ASTRA),
]

import numpy as np
import kickmix as km
from dqi import verify_submission_dqi as V

# ------------------------------------------------------------------
# 1. Exact Toffoli profiler on converter (finish_map) + terminal (SeqEnd)
# ------------------------------------------------------------------
print("=== PART 1: EXACT SUBROUTINE TOFFOLI BREAKDOWN ===", flush=True)
t0 = time.monotonic()
import source_cache
close_sc = source_cache.activate(ASTRA / "fusion/conf_build/dqi_source/src")
os.chdir(ASTRA / "fusion/conf_build/dqi_source/src")
import v7_pipeline as V7
V7.configure()
close_sc()
print(f"V7 configured in {time.monotonic()-t0:.1f}s", flush=True)
import confluent_ext as CE
inst = CE.install(V7)
import npclose as NPC
NPC.install(V7.P.Arithmetic, CE, enable=True)

# Load fusion_hook + held_phase_splice (timed-mask) + terminal_jet_native + converter + coupled + fusion_core
import terminal_jet_native as TJN
import split_finish as SF
import converter as CONV
import neon_kernels as NEON
import fusion_core as FC
import inverse19 as INV19

class CountingBuilder:
    """Wrap CircuitBuilder with cached attributes so CX has zero Python wrapper overhead."""
    def __init__(self, inner):
        self._b = inner
        self.stack = []
        self.counts = Counter()
        self.q_peak = 0
        # Bind fast pass-throughs directly!
        for fast in ("cx", "x", "z", "cz", "swap", "hmr", "r", "bit_store", "bit_invert",
                     "push_condition", "pop_condition", "alloc_bits", "free", "neg",
                     "info_tag", "create_quantum_register", "create_classical_register"):
            if hasattr(inner, fast):
                setattr(self, fast, getattr(inner, fast))

    @property
    def num_allocated_qubits(self):
        return self._b.num_allocated_qubits

    def alloc_qubits(self, *a, **kw):
        r = self._b.alloc_qubits(*a, **kw)
        q = self._b.num_allocated_qubits
        if q > self.q_peak:
            self.q_peak = q
        return r

    def push_tag(self, name):
        self.stack.append(name)

    def pop_tag(self):
        self.stack.pop()

    def _charge(self, kind, n=1):
        key = "/".join(self.stack) if self.stack else "(root)"
        self.counts[(key, kind)] += n

    def ccx(self, *a, **kw):
        self._charge("ccx", 1)
        return self._b.ccx(*a, **kw)

    def cswap(self, *a, **kw):
        self._charge("cswap", 1)
        return self._b.cswap(*a, **kw)

    def init_and(self, *a, **kw):
        self._charge("init_and", 1)
        return self._b.init_and(*a, **kw)

    def del_and(self, *a, **kw):
        self._charge("del_and", 1)
        return self._b.del_and(*a, **kw)

    def ccz(self, x, y, z, *a, **kw):
        if isinstance(x, km.q) and isinstance(y, km.q) and isinstance(z, km.q):
            self._charge("ccz_qqq", 1)
        else:
            self._charge("ccz_bqq_0T", 1)
        return self._b.ccz(x, y, z, *a, **kw)

    def __getattr__(self, name):
        fn = getattr(self._b, name)
        setattr(self, name, fn)
        return fn

def wrap_fn(scope_or_obj, key, tag, cb):
    is_dict = isinstance(scope_or_obj, dict)
    orig = scope_or_obj[key] if is_dict else getattr(scope_or_obj, key)
    def wrapped(*a, **kw):
        cb.push_tag(tag)
        try:
            return orig(*a, **kw)
        finally:
            cb.pop_tag()
    if is_dict:
        scope_or_obj[key] = wrapped
    else:
        setattr(scope_or_obj, key, wrapped)
    return orig

# Build standalone converter (D: 36 words, N: 35 words, occupied: 13 qubits -> 865 entry)
# using exact timed-mask + terminal_jet_native + fusion_core + converter.py!
scope = SF.make_scope(V7, CE, OUT)
TJN.install_scope(scope)
# Apply fusion_core's converter hooks
import compact_inverse22 as ci
import nested_norm_inverse as nni
ci.compact_inverse_twelve = NEON.compact_inverse_twelve_61
FC.WIDTH = 889
def _deferred(builder, source):
    if builder.num_allocated_qubits + 18 <= 889:
        return NEON.inverse_twelve_deferred_61(builder, source)
    return nni._orig_deferred(builder, source)
nni._orig_deferred = nni.inverse_twelve_deferred
nni.inverse_twelve_deferred = _deferred
FC.install_returns(V7, CE)
FC.install_scalars(scope)
FC.install_border(scope)
# Also install reverse_pair from converter.py for reverse final_cells ONLY!
orig_final = scope['final_cells']
CONV.install(scope, V7, CE, FC.counts)
rev_final = scope['final_cells']
def both_final(b, A, Be, U, W, H, reverse, recs=None):
    if reverse:
        return rev_final(b, A, Be, U, W, H, True, recs)
    return orig_final(b, A, Be, U, W, H, False, recs)
scope['final_cells'] = both_final

# Instrument key converter functions!
raw_b = km.CircuitBuilder()
raw_b.set_max_qubits(889)
cb = CountingBuilder(raw_b)

for k in ['scalar_div', '_border', 'fwalk', 'final_cells', 'direct_cross', 'xform',
          'centre_fused', 'multi_div', 'restore_divide', 'source_return',
          'source_reentry', 'source_to_payloads', 'jet_prefix', 'top_trace', 'mul_keep']:
    if k in scope:
        wrap_fn(scope, k, k, cb)
wrap_fn(CE, 'restore_multi', 'CE.restore_multi', cb)
wrap_fn(V7.P.DirectArithmetic, 'divide_deferred', 'O.divide_deferred', cb)
wrap_fn(V7.P.DirectArithmetic, 'restore_with_shared_norm', 'O.restore_shared', cb)

D = [cb.create_quantum_register(12, f"D{i}") for i in range(36)]
N = [cb.create_quantum_register(12, f"N{i}") for i in range(35)]
occ = cb.create_quantum_register(13, "occ")
assert cb.num_allocated_qubits == 865

cb.push_tag("CONV_FWD")
rec = scope['finish_map'](cb, D, N, False, None)
cb.pop_tag()
t_fwd = raw_b.finish_circuit if False else None

cb.push_tag("CONV_RET")
scope['finish_map'](cb, D, N, True, rec)
cb.pop_tag()

circ = raw_b.finish_circuit()
stats = circ.operation_statistics()
print(f"Converter roundtrip built in {time.monotonic()-t0:.1f}s: Q={circ.num_qubits}, static_T={stats.num_toffoli_like}, "
      f"CCX={stats.get('CCX',0)}, CCZ={stats.get('CCZ',0)}, CSWAP={stats.get('CSWAP',0)}", flush=True)

# Aggregate by top-level and 2-level tags (excluding ccz_bqq_0T!)
agg = Counter()
by_leaf = Counter()
for (path, kind), cnt in cb.counts.items():
    if kind == "ccz_bqq_0T":
        continue
    parts = path.split("/")
    top = parts[0]
    sub = "/".join(parts[:2])
    leaf = parts[0] + "::" + parts[-1]
    agg[top] += cnt
    agg[sub] += cnt
    by_leaf[leaf] += cnt

print("\n--- CONVERTER BY TOP / SUBSTAGE (non-Clifford T) ---")
for k, v in sorted(agg.items(), key=lambda kv: (-kv[1], kv[0])):
    print(f"  {v:7d}  {k}")

print("\n--- CONVERTER BY LEAF FUNCTION (non-Clifford T) ---")
for k, v in sorted(by_leaf.items(), key=lambda kv: (-kv[1], kv[0])):
    print(f"  {v:7d}  {k}")

# Also measure exact T of npclose._body (single call) and synthesis prefix+closing!
print("\n=== PART 2: SYNTHESIS + ENDNODE EXACT BREAKDOWN ===", flush=True)
b2 = km.CircuitBuilder(); b2.set_max_qubits(889)
cb2 = CountingBuilder(b2)
src24 = cb2.alloc_qubits(24)
val24 = cb2.alloc_qubits(24)
rec24 = V7.P.Arithmetic.emit_prefix(cb2, src24, val24)
t_pre = sum(v for (p, k), v in cb2.counts.items() if k != "ccz_bqq_0T")
cb2.counts.clear()
V7.P.Arithmetic.emit_closing(cb2, src24, val24, rec24)
c2 = b2.finish_circuit()
print(f"Single unguarded npclose: prefix={t_pre} T, closing={c2.operation_statistics().num_toffoli_like - t_pre} T, total={c2.operation_statistics().num_toffoli_like} T, Q={c2.num_qubits}")

# Measure exact cost of each piece of phase_inverse12 and inverse_closed
b3 = km.CircuitBuilder(); b3.set_max_qubits(200)
x24 = b3.alloc_qubits(24)
V7.P.Arithmetic.inverse_closed(b3, x24)
c3 = b3.finish_circuit()
print(f"inverse_closed(24): T={c3.operation_statistics().num_toffoli_like}, Q={c3.num_qubits}")

b4 = km.CircuitBuilder(); b4.set_max_qubits(200)
x24 = b4.alloc_qubits(24)
V7.P.Arithmetic.inverse_deferred(b4, x24)
c4 = b4.finish_circuit()
print(f"inverse_deferred(24): T={c4.operation_statistics().num_toffoli_like}, Q={c4.num_qubits}")

# ------------------------------------------------------------------
# 3. PART A: Fast pure-Python failure census on the 5 failing inputs
#    AND 50,000 random DQI shots in the exact confluent_ext recurrence!
# ------------------------------------------------------------------
print("\n=== PART 3: PART A FAILURE ROOT-CAUSE ANATOMY ===", flush=True)
sys.path.insert(0, str(ASTRA / "fusion/fixed_input/src/dqi_math"))
import model as M
spec = V.ProblemSpecDQI.benchmark_instance()
tables = V.FieldTables(km.GF2Field(12))
wp = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2

# Build exact public_geometry matrix from confluent_ext!
import public_geometry as Public
geom = Public.geometry()
fwd_rows = geom['forward_rows']  # 840 rows of 840-bit ints!

def kmul24(a, b):
    a0, a1, b0, b1 = a & 4095, a >> 12, b & 4095, b >> 12
    aa, bb = M.mul(a0, b0), M.mul(a1, b1)
    return (aa ^ M.mul(2048, bb)) | ((M.mul(a0 ^ a1, b0 ^ b1) ^ aa) << 12)

def kinv24(x):
    if not x: return 0
    a0, a1 = x & 4095, x >> 12
    n = M.mul(a0, a0) ^ M.mul(a0, a1) ^ M.mul(2048, M.mul(a1, a1))
    ni = M.inv(n)
    return M.mul(a0 ^ a1, ni) | (M.mul(a1, ni) << 12)

def ksq24(x):
    a0, a1 = x & 4095, x >> 12
    return (M.mul(a0, a0) ^ M.mul(2048, M.mul(a1, a1))) | (M.mul(a1, a1) << 12)

def ksqrt24(x):
    y1 = M.sqrt(x >> 12)
    return M.sqrt((x & 4095) ^ M.mul(2048, M.mul(y1, y1))) | (y1 << 12)

def kap(a):
    t = 2 * a
    return 2048 ^ M.mul(t, t) ^ t

def at24(x, a):
    return x ^ M.mul(x >> 12, 2 * a)

def g0(a, b):
    return M.sqrt((2 * a) ^ kap(a) ^ kap(b) ^ 2048)

def b_mult(PB, a, b):
    c0, c1 = PB & 4095, PB >> 12
    s0, s1 = M.sqrt(c0), M.sqrt(c1)
    return (s0 ^ M.mul(g0(a, b), s1)) | (s1 << 12)

# Fast confluent geometry directly from U!
U = list(geom['U'])
LU = len(U)
# Precompute V[a, r] and E0[a, r] for a in 0..16, r in 1..70
V_tbl = [[0]*71 for _ in range(17)]
E_tbl = [[0]*71 for _ in range(17)]
for a in range(17):
    al = (2*a) | 4096
    pw = [1]
    for _ in range(70): pw.append(kmul24(pw[-1], al))
    rk = M.sqrt(kap(0) ^ kap(a))
    for r in range(1, 71):
        v = d = 0
        for j in range(max(0, LU - r)):
            u_jr = U[j + r]
            if u_jr:
                v ^= kmul24(u_jr, pw[j])
                if j & 1:
                    d ^= kmul24(u_jr, pw[j - 1])
        V_tbl[a][r] = v
        E_tbl[a][r] = kmul24(rk, ksqrt24(d)) ^ ksqrt24(v)

def check_confluent_events(S_arr, first_test=17):
    """Exact word-level trace of confluent_ext slots 0..32; returns list of zero events."""
    Y = [0]*17
    E0 = [0]*17
    for r in range(1, 71):
        sr = int(S_arr[r-1])
        if not sr: continue
        sr_rt = M.sqrt(sr)
        for a in range(17):
            Y[a] ^= kmul24(sr, V_tbl[a][r])
            if a >= 1:
                # wait: E_tbl[a][r] needs sqrt(sr)!
                # Wait: in confluent_geometry: val = kmul(rk, kmul(sqrt(c), ksqrt(Dv))) ^ ksqrt(kmul(c, V))
                # Since ksqrt(c * V) = sqrt(c) * ksqrt(V), BOTH terms scale by sqrt(sr)!
                E0[a] ^= kmul24(sr_rt, E_tbl[a][r])
    events = []
    if Y[0] == 0:
        events.append((0, 'Y0=0'))
    heads = [kinv24(Y[0])]
    for a in range(1, 17):
        s = 2*a - 1
        n, d, e = Y[a], 1, E0[a]
        # single step b=0
        k0 = kap(0) ^ kap(a)
        ki0 = M.inv(k0)
        e ^= kmul24(b_mult(heads[0], a, 0), n)
        n, d = kmul24(d ^ kmul24(at24(heads[0], a), n), ki0), n
        e = kmul24(e, ki0)
        for bb in range(1, a):
            kb = kap(bb) ^ kap(a)
            kib = M.inv(kb)
            PA, PB = heads[2*bb-1], heads[2*bb]
            # A half
            e ^= kmul24(M.sqrt(PA >> 12), n)
            n, d = kmul24(d ^ kmul24(at24(PA, a), n), kib), n
            # B half
            e ^= kmul24(b_mult(PB, a, bb), n)
            n, d = kmul24(d ^ kmul24(at24(PB, a), n), kib), n
            e = kmul24(e, kib)
        swapped = False
        if n == 0:
            if s >= first_test:
                n, d = d, n; swapped = True
                events.append((s, 'tail_n=0'))
            else:
                events.append((s, 'EARLY_n=0'))
        if n == 0:
            events.append((s, 'BOTH_n=d=0'))
        p = at24(kmul24(d, kinv24(n)), a)
        x = kmul24(e, kinv24(n)) ^ M.sqrt(p >> 12)
        if x == 0:
            events.append((s+1, 'x=0_after_swap' if swapped else 'ISOLATED_x=0'))
        q = at24(ksq24(kinv24(x)), a)
        heads.append(p); heads.append(q)
    return heads, events

census = json.loads((OPUS / "results/qv2_failure_census.json").read_text())
print("Checking all 5 failing inputs from qv2_failure_census.json:")
for run in census['runs']:
    for f in run.get('failures', []):
        _, ev = check_confluent_events(f['syndromes'], first_test=17)
        print(f"  salt={run['salt']!r:11s} b={f['batch']:3d} s={f['shot']:3d} w={f['weight']} events={ev}", flush=True)

# Also sample 20,000 random shots and tally ALL early/isolated zero events!
rng = np.random.default_rng(20261225)
ev_cnt = Counter()
t_s = time.monotonic()
N_TEST = 10000
for batch in range(N_TEST // 256):
    syn, mbuc, ph = V.sample_shots(spec, tables, rng, 256, wp)
    for row in syn:
        _, ev = check_confluent_events(row, first_test=17)
        for s_idx, kind in ev:
            if kind != 'tail_n=0' and kind != 'x=0_after_swap':
                ev_cnt[(kind, s_idx)] += 1
print(f"Random {N_TEST} shots ({time.monotonic()-t_s:.1f}s) non-tail events: {dict(ev_cnt)}", flush=True)
