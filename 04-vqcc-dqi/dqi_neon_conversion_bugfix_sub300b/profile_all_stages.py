# SPDX-License-Identifier: Apache-2.0
"""Fast exact Toffoli profiler for extract, terminal, synthesis, and Syed v7 converter."""
import os, sys, time
from collections import Counter
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
ASTRA = PROJ / "sota_strike/dqi_astra_q889_grand_fusion"
ASTRA2 = PROJ / "sota_strike/dqi_astra_313b_to_sub295b"
OUT = PROJ / "sota_strike/dqi_neon_conversion_bugfix_sub300b"

sys.path[:0] = [
    str(ASTRA / "fusion/conf_build/dqi_source/src/pro1_controller_bundle/1_task/official"),
    str(ASTRA / "fusion/conf_build/dqi_source/src/pro1_controller_bundle/1_task/verifiers"),
    str(ASTRA / "fusion/conf_build/dqi_source/src/controller_work/after_v3/integration_v7"),
    str(ASTRA / "fusion/code"),
    str(ASTRA / "fusion/fixed_input/runs/20261119T020200Z-return-payments"),
    str(ASTRA / "fusion/fixed_input/runs/20261119T020000Z-dqi-peak"),
    str(ASTRA / "fusion/fixed_input/runs/20261118T033800Z-dqi-block-source"),
    str(ASTRA / "fusion/fixed_input/runs/20261118T032100Z-dqi-outer-splice"),
    str(ASTRA),
]

import kickmix as km
import source_cache
close_sc = source_cache.activate(ASTRA / "fusion/conf_build/dqi_source/src")
os.chdir(ASTRA / "fusion/conf_build/dqi_source/src")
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

# Apply neon_kernels + fusion_core returns
import compact_inverse22 as ci, nested_norm_inverse as nni, neon_kernels as NEON, fusion_core as FC
ci.compact_inverse_twelve = NEON.compact_inverse_twelve_61
FC.WIDTH = 889
orig_def = nni.inverse_twelve_deferred
def _def(builder, source):
    return NEON.inverse_twelve_deferred_61(builder, source) if builder.num_allocated_qubits + 18 <= 889 else orig_def(builder, source)
nni.inverse_twelve_deferred = _def
FC.install_returns(V7, CE)

# Helper: measure real Kickmix static_T (no del_and double counting!) via a tiny delta tracker!
class FastTBuilder:
    def __init__(self, inner):
        self._b = inner
        self.stack = []
        self.t_counts = Counter()
        for fast in ("cx", "x", "z", "cz", "swap", "hmr", "r", "bit_store", "bit_invert",
                     "push_condition", "pop_condition", "alloc_bits", "free", "neg",
                     "info_tag", "create_quantum_register", "create_classical_register",
                     "alloc_qubits", "del_and"):
            if hasattr(inner, fast):
                setattr(self, fast, getattr(inner, fast))

    @property
    def num_allocated_qubits(self):
        return self._b.num_allocated_qubits

    def _add(self):
        k = "/".join(self.stack) if self.stack else "(root)"
        self.t_counts[k] += 1

    def ccx(self, *a, **kw): self._add(); return self._b.ccx(*a, **kw)
    def cswap(self, *a, **kw): self._add(); return self._b.cswap(*a, **kw)
    def init_and(self, *a, **kw): self._add(); return self._b.init_and(*a, **kw)
    def ccz(self, x, y, z, *a, **kw):
        if isinstance(x, km.q) and isinstance(y, km.q) and isinstance(z, km.q):
            self._add()
        return self._b.ccz(x, y, z, *a, **kw)
    def __getattr__(self, name):
        fn = getattr(self._b, name); setattr(self, name, fn); return fn

def wrap(obj, attr, tag, cb):
    orig = getattr(obj, attr)
    def w(*a, **kw):
        cb.stack.append(tag)
        try: return orig(*a, **kw)
        finally: cb.stack.pop()
    setattr(obj, attr, w)

# 1. Measure Syed v7 NewOuter + P.Finish + P.Seam (the original half-Euclid converter!)
t0 = time.monotonic()
b = km.CircuitBuilder(); b.set_max_qubits(890)
D = [b.create_quantum_register(12, f"D{i}") for i in range(36)]
N = [b.create_quantum_register(12, f"N{i}") for i in range(35)]
gf = b.alloc_qubits(1)[0]
go = b.alloc_qubits(12)
outer = V7.NewOuter.emit_prefix(b, D, N, gauge_flag=gf, gauge_other=go, fused=False)
t_o1 = b.finish_circuit if False else None
fin = V7.P.Finish.emit_prefix(b, D, N)
rec_inv = V7.P.Finish.emit_closing_keep_inverse(b, D, N, fin)
V7.P.Seam.outer_closing_with_inverse(outer.lender, D, N, outer, rec_inv)
c_v7 = b.finish_circuit()
print(f"Syed v7 (NewOuter+Finish+Seam) roundtrip ({time.monotonic()-t0:.1f}s): Q={c_v7.num_qubits}, static_T={c_v7.operation_statistics().num_toffoli_like}", flush=True)

# 2. Measure SeqEnd (terminal) fwd+ret breakdown!
import endnode as EN
t0 = time.monotonic()
b = km.CircuitBuilder(); b.set_max_qubits(889); cb = FastTBuilder(b)
S = [cb.create_quantum_register(12, f"S{i}") for i in range(70)]
carry = cb.alloc_qubits(24)
heads = [km.array([*S[2*i], *S[2*i+1]]) for i in range(33)]
SE = EN.SeqEnd(CE.SLOT_NODE, V7.P.Tail)
wrap(SE.PA, 'forward', 'PA_fwd', cb); wrap(SE.PA, 'reverse', 'PA_ret', cb)
wrap(SE.PB, 'forward', 'PB_fwd', cb); wrap(SE.PB, 'reverse', 'PB_ret', cb)
cb.stack.append('TERM_FWD')
N2, D2, R2 = SE.forward(cb, heads, S[66], S[67], S[68], S[69], carry[:12])
cb.stack.pop()
cb.stack.append('TERM_RET')
SE.reverse(cb, heads, N2, D2, R2)
cb.stack.pop()
c_term = b.finish_circuit()
print(f"\nSeqEnd roundtrip ({time.monotonic()-t0:.1f}s): Q={c_term.num_qubits}, static_T={c_term.operation_statistics().num_toffoli_like}", flush=True)
for k, v in sorted(cb.t_counts.items()):
    print(f"  {v:6d}  {k}")

# 3. Measure Extractor (already patched with aligned 6..16 + carry_flip cut=15 in fusion/code/confluent_ext.py!)
ext = inst['ext']
t0 = time.monotonic()
b = km.CircuitBuilder(); b.set_max_qubits(889); cb = FastTBuilder(b)
S = [cb.create_quantum_register(12, f"S{i}") for i in range(70)]
carry = cb.alloc_qubits(24)
heads = [km.array([*S[2*i], *S[2*i+1]]) for i in range(33)]
for attr in ['hoist_block4', 'plain_query', 'joint_half', 'chart_enter', 'carry_erase', 'carry_rebuild', 'prev_flag', 'zero']:
    wrap(ext, attr, attr, cb)
wrap(CE.flip_payment, 'forward', 'carry_flip_fwd', cb)
wrap(CE.flip_payment, 'reverse', 'carry_flip_ret', cb)
wrap(V7.P.Arithmetic, 'inverse_deferred', 'A.inv_def', cb)
wrap(V7.P.Arithmetic, 'inverse_closed', 'A.inv_cls', cb)
wrap(V7.P.Arithmetic, 'emit_prefix', 'A.emit_pre', cb)
wrap(V7.P.Arithmetic, 'phase_affine_quotient', 'A.phase_aff', cb)

cb.stack.append('EXT_FWD')
rec = ext.prefix(cb, heads, carry)
cb.stack.pop()
cb.stack.append('EXT_RET')
ext.closing(cb, heads, carry, rec)
cb.stack.pop()
c_ext = b.finish_circuit()
print(f"\nExtractor roundtrip ({time.monotonic()-t0:.1f}s): Q={c_ext.num_qubits}, static_T={c_ext.operation_statistics().num_toffoli_like}", flush=True)
by_leaf = Counter()
for k, v in cb.t_counts.items():
    parts = k.split("/")
    by_leaf[parts[0] + "::" + parts[-1]] += v
for k, v in sorted(by_leaf.items(), key=lambda kv: -kv[1]):
    print(f"  {v:7d}  {k}")
