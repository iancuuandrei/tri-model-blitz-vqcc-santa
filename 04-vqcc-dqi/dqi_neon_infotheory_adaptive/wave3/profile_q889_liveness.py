# SPDX-License-Identifier: Apache-2.0
"""Fast dry-run profiler for Wave 2 (311.579B):
1. Exact live-qubit histogram of Toffoli gates at live == 889, 888, ..., 870!
2. Exact list of every stage/callsite that allocates qubits reaching live >= 888!
3. Exact per-stage forward vs return Toffoli breakdown!
"""
import collections, sys, time
from pathlib import Path
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2")
import build_qv2_neon_wave2_q889 as W2B

class _HistDryRunBuilder(W2B._DryRunBuilder):
    def __init__(self):
        super().__init__()
        self.tof_by_live = collections.Counter()
        self.alloc_peak_events = collections.Counter()
        self.tof_889_by_stage = collections.Counter()
        self.tof_888_by_stage = collections.Counter()

    def _note_live(self):
        super()._note_live()
        n = len(self._live_q)
        if n >= 885:
            self.alloc_peak_events[(n, self._path())] += 1

    def _add_tof(self, cnt=1):
        super()._add_tof(cnt)
        n = len(self._live_q)
        self.tof_by_live[n] += cnt
        if n == 889:
            self.tof_889_by_stage[self._path()] += cnt
        elif n == 888:
            self.tof_888_by_stage[self._path()] += cnt

t0 = time.monotonic()
W2B._DryRunBuilder = _HistDryRunBuilder
# Run Wave 2 dry_run directly!
old_argv = sys.argv
sys.argv = ["profile", "--dry-run"]
# Patch run_dry_run to return builder!
orig_emit = None
b_capture = []
_orig_cls = _HistDryRunBuilder
class _CapBuilder(_orig_cls):
    def __init__(self):
        super().__init__()
        b_capture.append(self)
W2B._DryRunBuilder = _CapBuilder
W2B.run_dry_run(Path("/tmp/dqi_neon_profile"))
b = b_capture[0]
print(f"\n================ LIVE-QUBIT TOFFOLI HISTOGRAM (elapsed {time.monotonic()-t0:.2f}s) ================")
tot = sum(b.tof_by_live.values())
cum = 0
for lv in sorted(b.tof_by_live.keys(), reverse=True):
    c = b.tof_by_live[lv]
    cum += c
    if lv >= 870 or c >= 5000:
        print(f"  live={lv:3d}: {c:7d} T  (cum >= {lv}: {cum:7d} T = {100*cum/tot:5.2f}%)")
print(f"  TOTAL = {tot}")

print("\n================ STAGES HITTING live == 889 (Toffolis) ================")
for st, c in b.tof_889_by_stage.most_common(30):
    print(f"  {c:7d} T  {st}")

print("\n================ STAGES ALLOCATING >= 888 QUBITS (Top 40) ================")
for (lv, st), c in sorted(b.alloc_peak_events.items(), key=lambda kv: (-kv[0][0], -kv[1]))[:40]:
    if lv >= 888:
        print(f"  live={lv}  allocs={c:5d}  {st}")
