# SPDX-License-Identifier: Apache-2.0
"""Word-level diagnosis of failing DQI shots with the QV2 kit's own word models (Apache-2.0):
src/dqi_end/confluent_model.py (confluent extractor + synthesis) and src/dqi_math/model.py (v12 conversion, half-Euclid
profile).  For each error pattern: syndromes, node data, extractor (domain failures / zero pivots / flags), synthesis
(N, D), half-Euclid profile and admitted-domain reasons of the converter, and quantities that are inverted.

usage: diagnose_failures.py QV2_SRC_DIR census.json [--random N]
"""
import json, sys, random, os
src = sys.argv[1]
sys.path.insert(0, os.path.join(src, 'dqi_end')); sys.path.insert(0, os.path.join(src, 'dqi_math'))
import model as M
import confluent_model as C

def analyse(pos, vals, j_min=15):
    err = {M.EXP[p]: v for p, v in zip(pos, vals)}
    S = M.syndromes(err)
    out = dict(weight=len(pos))
    G, Yd = C.data(S)
    out['zero_node_values'] = [a for a in C.NODES if Yd[a][0] == (0, 0)]
    out['zero_node_derivs'] = [a for a in C.NODES if Yd[a][1] == (0, 0)]
    try:
        P, flags = C.extractor_conf(Yd, j_min, check_w=False)
    except M.DomainFailure as ex:
        out['extractor_failure'] = str(ex); return out
    out['flags_true'] = sorted(k for k, f in flags.items() if f)
    out['zero_heads'] = [s for s in range(35) if P[s] == (0, 0)]
    out['heads_c1_zero'] = [s for s in range(35) if P[s][1] == 0]
    out['heads_c0_zero'] = [s for s in range(35) if P[s][0] == 0]
    N, D = C.synthesis(P, flags)
    D = list(D) + [0] * (36 - len(D)); N = list(N) + [0] * (35 - len(N))
    out['degD'] = len(M.trim(D)) - 1
    degrees, reasons = M.half_profile_admitted(D)
    out['half_profile'] = degrees; out['half_reasons'] = reasons
    sD = [M.sqrt(x) for x in D]
    out['D35_zero'] = D[35] == 0
    ev = M.Euclid()
    try:
        z = M.conversion(D, N, ev)
        out['conv_profile'] = ev.profile; out['conv_steps'] = ev.steps
    except (M.DomainFailure, AssertionError) as ex:
        out['conversion_failure'] = str(ex)
    return out

census = json.load(open(sys.argv[2]))
for run in census['runs']:
    for f in run.get('failures', []):
        r = analyse(f['positions'], f['values'])
        print(json.dumps(dict(salt=run['salt'], batch=f['batch'], shot=f['shot'], kind=f['kind'], **r)), flush=True)
if '--random' in sys.argv:
    n = int(sys.argv[sys.argv.index('--random') + 1])
    rng = random.Random(1)
    import collections
    cnt = collections.Counter()
    for i in range(n):
        t = rng.choice(range(28, 36))
        pos = rng.sample(range(4095), t); vals = [rng.randrange(1, 4096) for _ in pos]
        r = analyse(pos, vals)
        cnt[(r.get('extractor_failure'), tuple(r.get('half_reasons', [])), r.get('conversion_failure'),
             len(r.get('zero_heads', [])) > 0)] += 1
    print('random', n, dict(cnt))
