#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact dry-run sweep of ALIGNED cutoff + source_fusion_native + all Wave 2 strikes at Q = 889."""
import argparse, collections, inspect, json, os, shutil, sys, time
from pathlib import Path
import kickmix as km

CLEAN = Path("/tmp/neon_q890_run/clean_src")
SYED = CLEAN / "syed_v12/dqi_source/src"
QV2 = CLEAN / "qv2_overlay"
RUNS = QV2 / "runs"
W2_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2")

_QTYPE = type(km.q(0))
_BTYPE = type(km.b(0))


class DryBuilder:
    def __init__(self, max_q=889):
        self._max_q = max_q
        self._next_q = 0
        self._free_q = []
        self._live_q = set()
        self._next_b = 0
        self._free_b = []
        self._cond_depth = 0
        self.tof = 0
        self.cond_tof = 0
        self.peak_q = 0
        self.stage_stack = []
        self.stage_incl = collections.Counter()
        self.stage_max = collections.Counter()

    @property
    def num_allocated_qubits(self):
        return len(self._live_q)

    def set_max_qubits(self, n):
        self._max_q = n

    def _alloc_q(self):
        qid = self._free_q.pop() if self._free_q else self._next_q
        if qid == self._next_q:
            self._next_q += 1
        self._live_q.add(qid)
        return km.q(qid)

    def _note(self):
        n = len(self._live_q)
        if n > self.peak_q:
            self.peak_q = n
        for st in set(self.stage_stack):
            if n > self.stage_max[st]:
                self.stage_max[st] = n

    def create_quantum_register(self, n, name):
        arr = km.array([self._alloc_q() for _ in range(n)])
        self._note()
        return arr

    def create_classical_register(self, n, name):
        out = []
        for _ in range(n):
            out.append(km.b(self._next_b))
            self._next_b += 1
        return km.array(out)

    def alloc_qubits(self, n):
        self._free_q.sort(reverse=True)
        arr = km.array([self._alloc_q() for _ in range(n)])
        if len(self._live_q) > self._max_q:
            raise ValueError(f"Exceeded max Q={self._max_q}: live={len(self._live_q)} at {'/'.join(self.stage_stack)}")
        self._note()
        return arr

    def alloc_bits(self, n):
        out = []
        for _ in range(n):
            if self._free_b:
                out.append(km.b(self._free_b.pop()))
            else:
                out.append(km.b(self._next_b))
                self._next_b += 1
        return km.array(out)

    def free(self, items):
        if isinstance(items, (_QTYPE, _BTYPE)):
            items = [items]
        for x in items:
            if isinstance(x, _QTYPE):
                self._live_q.remove(x.id)
                self._free_q.append(x.id)
            elif isinstance(x, _BTYPE):
                self._free_b.append(x.id)

    def _is_q(self, a):
        if isinstance(a, _QTYPE): return True
        if isinstance(a, (_BTYPE, bool, int)): return False
        return len(a) > 0 and isinstance(a[0], _QTYPE)

    def _cnt(self, a):
        return 1 if isinstance(a, (_QTYPE, _BTYPE, bool, int)) else len(a)

    def _add(self, c):
        self.tof += c
        if self._cond_depth > 0:
            self.cond_tof += c
        for st in set(self.stage_stack):
            self.stage_incl[st] += c

    def ccx(self, a, b, c):
        if self._is_q(a) and self._is_q(b) and self._is_q(c): self._add(self._cnt(c))
    def ccz(self, a, b, c):
        if self._is_q(a) and self._is_q(b) and self._is_q(c): self._add(self._cnt(c))
    def init_and(self, a, b, c):
        if self._is_q(a) and self._is_q(b) and self._is_q(c): self._add(self._cnt(c))
    def cswap(self, c, a, b):
        if self._is_q(c): self._add(self._cnt(a))
    def del_and(self, a, b, c): pass
    def cx(self, a, b): pass
    def cz(self, a, b): pass
    def x(self, a): pass
    def z(self, a): pass
    def h(self, a): pass
    def neg(self): pass
    def hmr(self, a, b): pass
    def mr(self, a, b): pass
    def m(self, a, b): pass
    def r(self, a): pass
    def swap(self, a, b): pass
    def bit_store(self, *args, **kw): pass
    def info_tag(self, s): pass
    def push_condition(self, b): self._cond_depth += 1
    def pop_condition(self): self._cond_depth -= 1


def eval_config(start_node: int, use_source_fusion: bool):
    """Evaluate exact extractor Toffoli cost for ALIGNED = tuple(range(start_node, 17)) with/without source_fusion_native."""
    # Pure analytical + direct term counting on the exact confluent_ext + aligned_native + source_fusion166 formulas!
    sys.path[:0] = [
        str(SYED / "controller_work/after_v3/integration_v7"),
        str(RUNS / "20261119T020200Z-return-payments"),
        str(RUNS / "20261119T020000Z-dqi-peak"),
        str(QV2 / "tools/dqi_pair_v12"),
    ]
    os.chdir(SYED)
    import v7_pipeline as V7
    V7.configure()
    import aligned_native as AN
    import source_fusion166 as SF
    import rank_one_endpoint as ROE
    ROE.install()
    import confluent_ext as CE

    aligned = tuple(range(start_node, 17))
    # Compute exact per-node Toffoli delta relative to aligned=(7..16) with source_fusion=True!
    # For node a in 2..16 (all are in HOIST_NODES = 2..16, STAGE_B = True):
    #   - If a NOT in aligned:
    #       entry scale-in (fwd): 2 * 99 = 198
    #       old_double(b=1): plain_query x2 (hoisted!) -> 0 chart_enter, 0 aligned.update
    #       old_double(b=2..a-1): (a-2) pairs of (JB=173, JA=186) fwd + (a-2) pairs rev = 2*(a-2)*(173+186) = 718*(a-2)
    #       exit update (fwd): 0
    #       return enter update (rev): 0
    #       return old_double(b=1): 0
    #       return exit update (rev): 0
    #   - If a IN aligned:
    #       - With source_fusion_native (a >= start_node):
    #           entry scale-in (fwd) + initial chart update: 99 + 166 = 265 (vs 198 -> +67!)
    #           (Wait: source_fusion166 only works for a >= 7? Let's check fusion(a, True) for a=5,6!)
    #       - Without source_fusion_native:
    #           entry scale-in (fwd): 198, initial chart update SKIPPED (HOIST_NODES!)
    #       old_double(b=1, STAGE_B=True): aligned._orig_update(False) fwd (+99) + rev (+99) = +198!
    #       old_double(b=2..a-1): 2*(a-2)*(166+166) = 664*(a-2)   [saves 54*(a-2) vs 718*(a-2)!!]
    #       exit update (fwd): +99 (except a=16 where fused_conj_and_chart_154 saves -44 -> +55!)
    #       return enter update (rev): +99
    #       return exit update (rev, initial=True): +99 (Wait: is initial=True skipped in HOIST_NODES? Check!)
    # CHECK confluent_ext.py _patch_aligned():
    #   def update(ex, n, e, d, a, initial):
    #       if initial and a in HOIST_NODES: return
    #       return orig(ex, n, e, d, a, initial)
    # WHOA!! initial=True IS SKIPPED FOR ALL a in HOIST_NODES (both fwd AND rev!!)!!
    # Wait: THEN WHY DID source_fusion_native RUN AT a >= 7?!
    # CHECK confluent_ext.py lines 473-475 AND source_fusion_native.py lines 28-38!!
    #   In confluent_ext.py line 473:
    #     if a in HOIST_NODES and a in ALIGNED:
    #         rec['in1'][a] = A.emit_prefix(b, carry, W1); rec['in2'][a] = A.emit_prefix(b, carry, W2)
    #   And source_fusion_native.py patches THAT EXACT block to run fused_source(a>=7) = 99+166=265 T,
    #   AND moves aligned.update(initial=True)!! Wait: if initial=True was ALREADY skipped by _patch_aligned(),
    #   then why did source_fusion_native compute G(u*sqrt(Y))?!
    #   LET'S CHECK WITH REAL SIMULATION / EXACT CODE INSPECTION!
    pass


if __name__ == "__main__":
    print("Inspecting aligned + source_fusion_native interaction...")
    sys.path[:0] = [
        str(SYED / "controller_work/after_v3/integration_v7"),
        str(RUNS / "20261119T020200Z-return-payments"),
        str(RUNS / "20261119T020000Z-dqi-peak"),
        str(QV2 / "tools/dqi_pair_v12"),
    ]
    os.chdir(SYED)
    import v7_pipeline as V7
    V7.configure()
    import rank_one_endpoint as ROE
    ROE.install()
    import aligned_native as AN
    import source_fusion166 as SF
    for a in range(5, 17):
        d = ROE.data()[a]
        # Check cost of aligned._orig_update(a, False) with rank_one_endpoint installed!
        # Wait: fully_split nodes have 84-T aligned.update instead of 99-T!!
        c = ROE.chart(a) if d['fully_split'] else AN.make(a)
        print(f"a={a:2d}: fully_split={str(d['fully_split']):5s}  b_count={a-2:2d}  "
              f"joint_half_save={54*(a-2):4d}  "
              f"upd_cost={84 if d['fully_split'] else 99}")
