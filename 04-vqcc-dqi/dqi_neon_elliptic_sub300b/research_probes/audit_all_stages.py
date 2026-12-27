"""Fast ext4 setup + exact subroutine Toffoli breakdown of converter, extract, endnode, and synthesis!"""
import os, sys, shutil, time, inspect
from collections import Counter
from pathlib import Path

t0 = time.monotonic()
SRC_D = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_q889_grand_fusion")
WORK = Path("/tmp/dqi_neon_work")
if not (WORK / "fusion/conf_build/dqi_source/src").exists():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    for p in SRC_D.iterdir():
        if p.is_file() and p.suffix in ('.py', '.json', '.sh'):
            shutil.copy2(p, WORK / p.name)
    (WORK / "fusion").mkdir()
    for sub in ("code", "conf_build", "fixed_input"):
        shutil.copytree(SRC_D / "fusion" / sub, WORK / "fusion" / sub)
    for fn in ("run.py", "input.json"):
        shutil.copy2(SRC_D / "fusion" / fn, WORK / "fusion" / fn)
    # Rewrite hardcoded /mnt/d/.../dqi_astra_q889_grand_fusion/fusion paths inside copied code/
    old_prefix = str(SRC_D / "fusion")
    new_prefix = str(WORK / "fusion")
    for p in (WORK / "fusion/code").glob("*.py"):
        txt = p.read_text()
        if old_prefix in txt:
            p.write_text(txt.replace(old_prefix, new_prefix))
print(f"[setup] ready in {time.monotonic()-t0:.2f}s", flush=True)

FUSION = WORK / "fusion"
SRC = FUSION / "conf_build/dqi_source/src"
os.chdir(SRC)
for p in [
    WORK,
    FUSION / "code",
    SRC / "controller_work/after_v3/integration_v7",
    FUSION / "fixed_input/runs/20261118T033800Z-dqi-block-source",
    FUSION / "fixed_input/runs/20261118T032100Z-dqi-outer-splice",
    FUSION / "fixed_input/runs/20261119T035200Z-dqi-split-finish",
    FUSION / "fixed_input/runs/20261119T020200Z-return-payments",
    FUSION / "fixed_input/runs/20261119T020000Z-dqi-peak",
]:
    sys.path.insert(0, str(p))

import source_cache
close_sources = source_cache.activate(SRC)
import kickmix as km
import v7_pipeline as V7
V7.configure()
close_sources()
print(f"[v7 configured] in {time.monotonic()-t0:.2f}s", flush=True)

from rank_one_endpoint import install as _install_pb
_install_pb()
import confluent_ext as CE
import terminal_jet_native
terminal_jet_native.patch_incumbent()
import textwrap, source_fusion_native as _fs
_np = textwrap.dedent(_fs.patch(inspect.getsource(CE.Ext.prefix), False))
exec(compile(_np, '<fused_src>', 'exec'), CE.__dict__)
CE.Ext.prefix = CE.prefix
inst = CE.install(V7)
import npclose as NPC
NPC.install(V7.P.Arithmetic, CE, enable=True)
import converter_hook
converter_hook.install(11, False)
import held_stage_hook
held_stage_hook.install(V7, CE, WORK / "fusion", 'joint', False, 'timed-mask')
import fusion_core
fusion_core.install(V7, CE, inst, WORK / "fusion")
f = inspect.getclosurevars(V7.emit).nonlocals['run'].__globals__
import converter
converter.install(f, V7, CE, fusion_core.counts)

class Meter:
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
                is_q = True
                if name == 'ccz' and not isinstance(a[0], km.q):
                    is_q = False
                if is_q:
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
    'top_trace', 'jet_prefix', 'mul_keep', 'xor_product'
]:
    wrap_in_dict(f, key)

O = f['O']
wrap_attr(O, 'divide_deferred', 'O.divide_deferred')
wrap_attr(O, 'restore_with_shared_norm', 'O.restore_with_shared_norm')
wrap_attr(O.A, 'product', 'O.A.product')
wrap_attr(O.A, 'emit_prefix', 'O.A.emit_prefix')
wrap_attr(CE, 'restore_multi', 'CE.restore_multi')
wrap_attr(CE, 'quotient_phase_multi', 'CE.quotient_phase_multi')

# Run standalone CONVERTER + CONVERTER_RETURN audit!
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
