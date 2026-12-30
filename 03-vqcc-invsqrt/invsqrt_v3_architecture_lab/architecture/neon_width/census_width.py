#!/usr/bin/env python3
"""Exact live-width, alloc-peak, and carry-bank census of key13 across all stages (forward and reverse)."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
from pathlib import Path

KEY13 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(KEY13))
sys.path.insert(0, str(KEY13 / "vendor"))

import core
import invsqrt_fc_narrow as NW
from oracle import config
import build as B

# Instrument Tape.alloc and Tape.install to record peak live wires separately for forward and reverse per stage!
orig_init = core.Tape.__init__
orig_alloc = core.Tape.alloc
orig_install = core.Tape.install
orig_tag = core.Tape.tag

def new_init(self, width=36):
    orig_init(self, width)
    self._mode = "fwd"
    self._stage_fwd_peak = {}
    self._stage_rev_peak = {}
    self._stage_entry = {}
    self._peak_events = []  # (stage, mode, live, free_after, op_len)

def new_tag(self, name):
    orig_tag(self, name)
    self._stage_entry[name] = self.live
    self._stage_fwd_peak[name] = max(self._stage_fwd_peak.get(name, 0), self.live)
    self._stage_rev_peak[name] = max(self._stage_rev_peak.get(name, 0), self.live)

def new_alloc(self, k=1):
    res = orig_alloc(self, k)
    if self.tags:
        nm = self.tags[-1][1]
        if self._mode == "fwd":
            self._stage_fwd_peak[nm] = max(self._stage_fwd_peak.get(nm, 0), self.live)
        else:
            self._stage_rev_peak[nm] = max(self._stage_rev_peak.get(nm, 0), self.live)
        if self.live >= 35:
            self._peak_events.append((nm, self._mode, self.live, len(self.free), k))
    return res

def new_install(self, start, func, spares=None):
    prev_mode = self._mode
    def wrapped():
        self._mode = "rev"
        if self.tags:
            nm = self.tags[-1][1]
            self._stage_rev_peak[nm] = max(self._stage_rev_peak.get(nm, 0), self.live)
        try:
            func()
        finally:
            self._mode = prev_mode
    return orig_install(self, start, wrapped, spares=spares)

core.Tape.__init__ = new_init
core.Tape.alloc = new_alloc
core.Tape.install = new_install
core.Tape.tag = new_tag

coef = config("root")
coef.setdefault("complement", False)
c, data = B.make(coef, "root")

print("=== STAGE WIDTH CENSUS (key13, cap=36) ===")
print(f"{'Stage':<12} {'Entry':>5} {'FwdPk':>5} {'RevPk':>5} {'AllPk':>5} {'FwdT':>8} {'RevT':>8} {'Fwd36':>6} {'Rev36':>6}")
stage_report = []
for nm, entry_n, all_pk, fwd_t, rev_t in data["stages"]:
    fp = c._stage_fwd_peak.get(nm, entry_n)
    rp = c._stage_rev_peak.get(nm, entry_n)
    f36 = sum(1 for e in c._peak_events if e[0] == nm and e[1] == "fwd" and e[2] == 36)
    r36 = sum(1 for e in c._peak_events if e[0] == nm and e[1] == "rev" and e[2] == 36)
    print(f"{nm:<12} {entry_n:>5} {fp:>5} {rp:>5} {all_pk:>5} {fwd_t:>8.2f} {rev_t:>8.2f} {f36:>6} {r36:>6}")
    stage_report.append({
        "stage": nm, "entry_live": entry_n, "fwd_peak": fp, "rev_peak": rp, "all_peak": all_pk,
        "fwd_t": fwd_t, "rev_t": rev_t, "fwd_hits_36": f36, "rev_hits_36": r36,
    })

print("\n=== ALL RECORDED ADDER ROWS (c.rows) ===")
print(f"{'Idx':>3} {'Stage':<10} {'len(tgt)':>8} {'free_f':>6} {'C_rev':>5} {'L':>3} {'fwdT':>6} {'revT':>6} {'plan(L,C)':>10} {'plan(L,C-1)':>11} {'cuccNeed':>8}")
rows_out = []
for idx, r in enumerate(c.rows):
    st, tgt, src, cin, ff, C, ft, rt = r
    n = len(tgt)
    fp_len = NW.free_prefix(src, n, cin)
    L = max(0, n - 2 - fp_len)
    pC = NW.plan(L, C)[1]
    pCm1 = NW.plan(L, C - 1)[1] if C >= 1 else float("inf")
    cn = NW.cuccaro_need(src, tgt, cin)
    print(f"{idx:>3} {st:<10} {n:>8} {ff:>6} {C:>5} {L:>3} {ft:>6.2f} {rt:>6.2f} {pC:>10.2f} {pCm1:>11.2f} {cn:>8}")
    rows_out.append({
        "idx": idx, "stage": st, "n": n, "free_fwd": ff, "C_rev": C, "L": L,
        "fwd_t": ft, "rev_t": rt, "plan_C": pC,
        "plan_Cm1": None if pCm1 == float("inf") else pCm1,
        "cuccaro_need": None if cn > 1000 else cn,
    })

# Also print NW.plan(L, C) table for L=1..14, C=1..6
print("\n=== NW.plan(L, C) EXPECTED TOFFOLIS (static) ===")
header = "L\\C | " + " | ".join(f"C={C:d}   " for C in range(1, 7))
print(header)
print("-" * len(header))
for L in range(1, 13):
    vals = []
    for C in range(1, 7):
        mv, cst = NW.plan(L, C)
        vals.append(f"{cst:6.2f}" if mv is not None else "  NONE")
    print(f"{L:3d} | " + " | ".join(vals))

(OUT / "census_width.json").write_text(json.dumps({
    "stages": stage_report,
    "rows": rows_out,
}, indent=2) + "\n")
print("\nSaved", OUT / "census_width.json")
