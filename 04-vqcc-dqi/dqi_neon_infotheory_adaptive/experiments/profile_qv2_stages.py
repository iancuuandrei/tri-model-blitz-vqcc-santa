"""Exact per-stage and per-kernel Toffoli + live-qubit profiler for qv2_m4 (fast via scan_positions=10)."""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
OUT = PROJ / "sota_strike/dqi_neon_infotheory_adaptive"
WORK = Path("/tmp/dqi_neon_m4/build")

# Ensure the unpacked source dirs from task-149 are on sys.path
CODE = WORK / "code"
ROOT = WORK / "conf_build/dqi_source/src"
FIX = WORK / "fixed_input"

sys.path[:0] = [
    str(CODE),
    str(ROOT / "controller_work/after_v3/integration_v7"),
    str(PROJ / "data/official/kickmix"),
    str(PROJ / "data/official/verifiers"),
]
os.chdir(ROOT)

import kickmix as km


class ProfileBuilder:
    """Thin proxy around km.CircuitBuilder tracking exact Toffolis and peak allocated qubits per scope."""

    def __init__(self, inner):
        self._b = inner
        self.toff = 0
        self.cond_toff = 0
        self.cond_depth = 0
        self.peak_q = 0
        self._stack = []

    def _bump_q(self):
        cur = self._b.num_allocated_qubits
        if cur > self.peak_q:
            self.peak_q = cur
        for frame in self._stack:
            if cur > frame[1]:
                frame[1] = cur

    def _bump_t(self, n=1, cond=False):
        self.toff += n
        if cond or self.cond_depth > 0:
            self.cond_toff += n

    def _count_vec(self, *args):
        # kickmix broadcasts arrays elementwise
        n = 1
        for a in args:
            if isinstance(a, (list, tuple)):
                if len(a) > n:
                    n = len(a)
            elif hasattr(a, "__len__") and not isinstance(a, (str, bytes)):
                try:
                    l = len(a)
                    if l > n:
                        n = l
                except Exception:
                    pass
        return n

    def alloc_qubits(self, n):
        r = self._b.alloc_qubits(n)
        self._bump_q()
        return r

    def create_quantum_register(self, n, name):
        r = self._b.create_quantum_register(n, name)
        self._bump_q()
        return r

    def push_condition(self, *args, **kw):
        self.cond_depth += 1
        return self._b.push_condition(*args, **kw)

    def pop_condition(self, *args, **kw):
        self.cond_depth -= 1
        return self._b.pop_condition(*args, **kw)

    def ccx(self, *args, **kw):
        # 3-qubit CCX (possibly with 4th classical cond or keyword)
        n = self._count_vec(*args[:3])
        is_c = (len(args) > 3) or ("condition" in kw)
        self._bump_t(n, is_c)
        return self._b.ccx(*args, **kw)

    def ccz(self, *args, **kw):
        # Note: in kickmix, ccz(q, q, b) is classically-controlled CZ (0 Toffolis!),
        # while ccz(q, q, q) is quantum CCZ (1 Toffoli!). Check types!
        n = self._count_vec(*args[:3])
        q_count = sum(1 for a in args[:3] if isinstance(a, km.q) or (hasattr(a, "__len__") and len(a) > 0 and isinstance(a[0], km.q)))
        if q_count >= 3:
            is_c = (len(args) > 3) or ("condition" in kw)
            self._bump_t(n, is_c)
        return self._b.ccz(*args, **kw)

    def cswap(self, *args, **kw):
        n = self._count_vec(*args[:3])
        is_c = (len(args) > 3) or ("condition" in kw)
        self._bump_t(n, is_c)
        return self._b.cswap(*args, **kw)

    def init_and(self, *args, **kw):
        n = self._count_vec(*args[:3])
        is_c = (len(args) > 3) or ("condition" in kw)
        self._bump_t(n, is_c)
        return self._b.init_and(*args, **kw)

    def del_and(self, *args, **kw):
        # del_and is MBU (HMR + CZ if m) -> 0 Toffolis!
        return self._b.del_and(*args, **kw)

    def __getattr__(self, name):
        return getattr(self._b, name)


# Let's import the patched component modules directly by mimicking component.py's setup
# Actually, component.py in /tmp/dqi_neon_m4/build/code/component.py ALREADY has all patches applied!
print("Loading patched qv2_m4 setup from /tmp/dqi_neon_m4/build/code/component.py ...", flush=True)
comp_src = (CODE / "component.py").read_text()
# Extract setup lines up to `b = km.CircuitBuilder()`
setup_part = comp_src.split("import kickmix as km\nb = km.CircuitBuilder()")[0]
# Replace BUILD extraction so we reuse already-extracted conf_build without wiping it!
setup_part = setup_part.replace("shutil.rmtree(BUILD, ignore_errors=True); BUILD.mkdir()", "pass")
setup_part = setup_part.replace("with zipfile.ZipFile(a.src / 'dqi_source_zip') as z:\n    z.extractall(BUILD)", "pass")
setup_part = setup_part.replace("shutil.copy(a.official / 'kickmix' / 'kickmix.so', OFF / 'kickmix.so')", "pass")
setup_part = setup_part.replace("shutil.copy(a.official / 'verifiers' / 'dqi' / 'verify_submission_dqi.py', VDIR / 'verify_submission_dqi.py')", "pass")
# endnode.py / confluent_ext.py in WORK/code were already patched once by task-149; skip re-running idempotent-unsafe patchers
import re
setup_part = re.sub(r"symmetric_debts\.fix\([^\n]*\)", "pass", setup_part)
setup_part = re.sub(r"terminal_guard\.patch\([^\n]*\)", "pass", setup_part)
setup_part = re.sub(r"ripple_mask_handoff\.patch\([^\n]*\)", "pass", setup_part)

sys.argv = [
    str(CODE / "component.py"),
    "--src", str(WORK / "src"),
    "--official", str(Path("/tmp/dqi_neon_m4/repo/official/2026-10-27")),
    "--out", str(WORK),
    "fullnp",
]
ns = {"__file__": str(CODE / "component.py"), "__name__": "__main__"}
exec(compile(setup_part, str(CODE / "component.py"), "exec"), ns)

V7 = ns["V7"]
CE = ns["CE"]
NPC = ns["NPC"]
inst = ns["inst"]

# Stats collector
stats = defaultdict(lambda: {
    "calls": 0,
    "toff_inclusive": 0,
    "cond_toff_inclusive": 0,
    "entry_q_min": 10**9,
    "entry_q_max": 0,
    "peak_q_max": 0,
    "max_delta_q": 0,
    "entry_q_hist": defaultdict(int),
})

pb = ProfileBuilder(km.CircuitBuilder())
pb.set_max_qubits(890)


def wrap_fn(obj, attr, label):
    orig = getattr(obj, attr)
    def wrapped(*args, **kw):
        t0 = pb.toff
        ct0 = pb.cond_toff
        eq = pb.num_allocated_qubits
        if label.startswith("stage:"):
            print(f"  >> ENTER {label} eq={eq} toff={t0}", flush=True)
        frame = [label, eq]
        pb._stack.append(frame)
        try:
            return orig(*args, **kw)
        finally:
            pb._stack.pop()
            dt = pb.toff - t0
            dct = pb.cond_toff - ct0
            pq = frame[1]
            if label.startswith("stage:"):
                print(f"  << EXIT  {label} dt={dt} peakQ={pq}", flush=True)
            st = stats[label]
            st["calls"] += 1
            st["toff_inclusive"] += dt
            st["cond_toff_inclusive"] += dct
            if eq < st["entry_q_min"]:
                st["entry_q_min"] = eq
            if eq > st["entry_q_max"]:
                st["entry_q_max"] = eq
            if pq > st["peak_q_max"]:
                st["peak_q_max"] = pq
            if pq - eq > st["max_delta_q"]:
                st["max_delta_q"] = pq - eq
            st["entry_q_hist"][eq] += 1
    setattr(obj, attr, wrapped)


def wrap_dict(d, key, label):
    orig = d[key]
    def wrapped(*args, **kw):
        t0 = pb.toff
        ct0 = pb.cond_toff
        eq = pb.num_allocated_qubits
        frame = [label, eq]
        pb._stack.append(frame)
        try:
            return orig(*args, **kw)
        finally:
            pb._stack.pop()
            dt = pb.toff - t0
            dct = pb.cond_toff - ct0
            pq = frame[1]
            st = stats[label]
            st["calls"] += 1
            st["toff_inclusive"] += dt
            st["cond_toff_inclusive"] += dct
            if eq < st["entry_q_min"]:
                st["entry_q_min"] = eq
            if eq > st["entry_q_max"]:
                st["entry_q_max"] = eq
            if pq > st["peak_q_max"]:
                st["peak_q_max"] = pq
            if pq - eq > st["max_delta_q"]:
                st["max_delta_q"] = pq - eq
            st["entry_q_hist"][eq] += 1
    d[key] = wrapped


# Wrap top-level stages (bypass assert_bindings check since we are wrapping for read-only profiling)
V7.assert_bindings = lambda: None
orig_emit_scan = V7.Adaptive.emit_scan
def fast_stub_scan(builder, D, N, masks, gauge, *args, **kw):
    eq = pb.num_allocated_qubits
    st = stats["stage:scan(stubbed_4026x11=44286)"]
    st["calls"] += 1
    st["toff_inclusive"] += 44286
    st["cond_toff_inclusive"] += 44286
    st["entry_q_min"] = min(st["entry_q_min"], eq)
    st["entry_q_max"] = max(st["entry_q_max"], eq)
    st["peak_q_max"] = max(st["peak_q_max"], eq + 10)
    st["max_delta_q"] = 10
    st["entry_q_hist"][eq] += 1
    gauge.scans = 1
    return {"point_tests": 4026, "full_cycle": True}
V7.Adaptive.emit_scan = fast_stub_scan

# open_gauge / close_gauge are pure classical + Z_IF (0 Toffolis); unwrap ProfileBuilder inside them for 10x speed!
for _gnm in ("open_gauge", "close_gauge"):
    _orig_g = getattr(V7.Adaptive, _gnm)
    def _mk_fast_g(og, lbl):
        def _fg(builder, *args, **kw):
            eq = pb.num_allocated_qubits
            r = og(pb._b, *args, **kw)
            st = stats[lbl]
            st["calls"] += 1
            st["entry_q_min"] = min(st["entry_q_min"], eq)
            st["entry_q_max"] = max(st["entry_q_max"], eq)
            st["peak_q_max"] = max(st["peak_q_max"], pb.num_allocated_qubits)
            st["entry_q_hist"][eq] += 1
            return r
        return _fg
    setattr(V7.Adaptive, _gnm, _mk_fast_g(_orig_g, f"stage:{_gnm}"))

wrap_fn(V7, "emit_key_prefix", "stage:key_prefix")
wrap_fn(V7, "emit_key_closing", "stage:key_closing")
wrap_fn(V7.NewOuter, "emit_prefix", "stage:conversion_fwd")
wrap_fn(V7.P.Finish, "emit_prefix", "stage:finish_fwd")
wrap_fn(V7.P.Finish, "emit_closing_keep_inverse", "stage:finish_ret")
wrap_fn(V7.P.Seam, "outer_closing_with_inverse", "stage:conversion_ret")

# Wrap extractor & endnode
ext = inst["ext"]
wrap_fn(ext, "prefix", "stage:extract_fwd")
wrap_fn(ext, "closing", "stage:extract_ret")
wrap_fn(CE, "restore_multi", "kernel:CE.restore_multi")

# Wrap arithmetic / inverse kernels
A = V7.P.Arithmetic
for nm in ("product", "emit_prefix", "emit_closing", "inverse_deferred", "inverse_closed", "repay_source_masks"):
    if hasattr(A, nm):
        wrap_fn(A, nm, f"kernel:A.{nm}")

import nested_norm_inverse as NNI
for nm in ("inverse_six_deferred", "inverse_twelve_deferred", "inverse_three"):
    if hasattr(NNI, nm):
        wrap_fn(NNI, nm, f"kernel:NNI.{nm}")

import compact_inverse22 as CI22
wrap_fn(CI22, "compact_inverse_twelve", "kernel:compact_inverse_twelve")

import phase_inverse12 as PI12
wrap_fn(PI12, "phase_inverse_twelve_polynomial", "kernel:phase_inv12")

import scalar_inverse_phase as SIP
if hasattr(SIP, "phase_inverse_six"):
    wrap_fn(SIP, "phase_inverse_six", "kernel:phase_inv6")

import tower_inverse as TI
for nm in ("xor_product", "init_norm", "invert_inplace", "phase_product"):
    if hasattr(TI, nm):
        wrap_fn(TI, nm, f"kernel:TI.{nm}")

wrap_fn(NPC, "emit_closing", "kernel:npclose.emit_closing")
wrap_fn(NPC, "closing_with_case1", "kernel:npclose.closing_with_case1")

# Wrap fusion_hook finish_map internals if available
import fusion_hook
orig_make_fm = fusion_hook.make_finish_map
def hooked_make_fm(v):
    fm, poly = orig_make_fm(v)
    gl = fm.__globals__
    for nm in ("finish_map", "final_cells", "fwalk", "centre_fused", "direct_cross",
               "xform", "multi_div", "restore_divide", "scalar_div", "top_trace",
               "source_return", "source_reentry", "source_to_payloads", "jet_prefix"):
        if nm in gl and callable(gl[nm]):
            wrap_dict(gl, nm, f"finish:{nm}")
    return gl["finish_map"], poly
fusion_hook.make_finish_map = hooked_make_fm

t0 = time.time()
S = [pb.create_quantum_register(12, f"S{i}") for i in range(70)]
E = [pb.create_classical_register(12, f"E{i}") for i in range(4095)]
import traceback
print("Running V7.emit(scan_positions=4095, stubbed scan) ...", flush=True)
try:
    V7.emit(pb, S, E, j_min=15, scan_positions=4095, stage=lambda m: print(f"    [stage_cb] {m} toff={pb.toff} q={pb.num_allocated_qubits}", flush=True))
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    raise
dt = time.time() - t0
c = pb.finish_circuit()
real_toff = c.operation_statistics().num_toffoli_like
print(f"Done in {dt:.1f}s! Q={c.num_qubits}, real_toff(scan=10)={real_toff}, counted_toff={pb.toff}, cond_toff={pb.cond_toff}", flush=True)

# Clean up defaultdicts for JSON
out = {
    "seconds": round(dt, 1),
    "Q": c.num_qubits,
    "real_toff_scan10": real_toff,
    "counted_toff_scan10": pb.toff,
    "cond_toff_scan10": pb.cond_toff,
    "stats": {},
}
for k, v in sorted(stats.items(), key=lambda kv: -kv[1]["toff_inclusive"]):
    vv = dict(v)
    vv["entry_q_hist"] = {str(ek): ev for ek, ev in sorted(v["entry_q_hist"].items())}
    out["stats"][k] = vv
    print(f"  {k:34s} calls={v['calls']:5d} toff={v['toff_inclusive']:7d} (cond={v['cond_toff_inclusive']:5d}) entryQ=[{v['entry_q_min']:3d},{v['entry_q_max']:3d}] peakQ={v['peak_q_max']:3d} dQ={v['max_delta_q']:2d}", flush=True)

out_path = OUT / "experiments/qv2_stage_profile.json"
out_path.write_text(json.dumps(out, indent=2) + "\n")
print(f"Saved {out_path}", flush=True)
