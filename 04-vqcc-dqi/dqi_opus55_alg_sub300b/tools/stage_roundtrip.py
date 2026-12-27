# SPDX-License-Identifier: Apache-2.0
"""Localise input-determined DQI failures by stage round trips on the tagged QV2 circuit.

The tagged circuit is [G][KF][CF][SCAN][CR][KR][G'] (gauge open, key forward, conversion+finish forward, scan,
finish+conversion return, key return, gauge close).  The scan only applies phases, so a value error must come from a
round trip that is not the identity.  We compile sub-circuits that drop middle blocks and run them on a batch whose
first lanes hold the failing syndromes and whose other lanes hold ordinary verifier draws (controls):
  T1 = G KF CF CR KR G'   (no scan)
  T2 = G KF KR G'         (no conversion)
usage: stage_roundtrip.py TAGGED.kmx census.json B1 B2 B3 B4 B5 B6   (B* = first line numbers of KF, CF, SCAN, CR, KR, G')
"""
import json, sys, time
import numpy as np
import kickmix_engine as E
from kickmix_engine.dqi import DQITask, pack_rows

path, census = sys.argv[1], json.load(open(sys.argv[2]))
KF, CF, SC, CR, KR, GC = (int(x) for x in sys.argv[3:9])
fails = [f for r in census['runs'] for f in r.get('failures', [])]

def build(keep):
    """keep: list of (lo, hi) 1-based inclusive line ranges to keep."""
    out = []
    with open(path) as fh:
        for i, line in enumerate(fh, 1):
            if any(lo <= i <= hi for lo, hi in keep):
                out.append(line)
    return ''.join(out)

N = 58467706
# register table from the kmx header (compile_text does not keep REGISTER names)
REGS, pending = {}, {}
with open(path) as fh:
    for line in fh:
        if line.startswith('APPEND_TO_REGISTER'):
            _, x, r = line.split(); pending.setdefault(r, []).append(int(x[1:]))
        elif line.startswith('REGISTER'):
            parts = line.split(None, 2); r = parts[1]; nm = parts[2].strip().strip('"')
            REGS[nm] = pending.pop(r, [])
        elif not line.startswith(('APPEND', 'REGISTER')) and len(REGS) >= 4165:
            break
assert all(f'S{i}' in REGS for i in range(70)) and all(f'E{j}' in REGS for j in range(4095)), len(REGS)
import os
variants = {
    'T1_noscan': [(1, SC - 1), (CR, N)],
    'T2_noconv': [(1, CF - 1), (KR, N)],
}
if os.environ.get('RT_CUTS'):
    # RT_CUTS="name:lo-hi,lo-hi;name2:..." explicit keep ranges (1-based inclusive line numbers; 'N' = last line)
    variants = {}
    for item in os.environ['RT_CUTS'].split(';'):
        nm, rng_s = item.split(':')
        variants[nm] = [(int(a), N if b == 'N' else int(b)) for a, b in (r.split('-') for r in rng_s.split(','))]
# verifier-like batch for controls
from dqi import verify_submission_dqi as v
spec = v.ProblemSpecDQI.benchmark_instance()
tables = v.FieldTables(v.km.GF2Field(12))
rng = np.random.default_rng(777)
syn, mbuc, ph = v.sample_shots(spec, tables, rng, 256)
for i, f in enumerate(fails):
    syn[i] = np.array(f['syndromes'])
for name, keep in variants.items():
    t0 = time.time()
    text = build(keep)
    nq = 889
    prog = E.compile_text(text, nq); del text
    syn_ids = [q for i in range(70) for q in REGS[f'S{i}']]
    e_ids = [b for j in range(4095) for b in REGS[f'E{j}']]
    comp = np.asarray(prog.bit_compact, dtype=np.int64)
    e_c = comp[np.asarray(e_ids, dtype=np.int64)]; keep_e = np.flatnonzero(e_c >= 0)
    qin = pack_rows(syn, 12)[None]
    bin_ = pack_rows(mbuc, 12)[keep_e][None]
    r = E.run_batches(prog, [12345], syn_ids, qin, e_c[keep_e], bin_, threads=2)
    val = E.words_to_bools(np.asarray(r['val_err']).reshape(1, 4))[0]
    print(json.dumps(dict(variant=name, failing_lanes_value_error=val[:len(fails)].astype(int).tolist(),
                          control_value_errors=int(val[len(fails):].sum()), seconds=round(time.time() - t0))), flush=True)
    del prog
