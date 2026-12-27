# SPDX-License-Identifier: Apache-2.0
"""Locate model words (N, D of the key equation, conversion output) inside circuit snapshots.

For every lane of a stage_snapshots.py batch, the QV2 kit's word models (Apache-2.0, `src/dqi_end/confluent_model.py`,
`src/dqi_math/model.py`) give N (35 words) and D (36 words). Each model bit is a 256-lane vector; a qubit whose
snapshot vector equals it (over the control lanes) is a location of that bit. Then the failing lanes are checked
against the model at the located qubits.

usage: locate_words.py SNAP.npz BOUNDARY KIT_SRC_DIR
"""
import sys, os
import numpy as np
snap, boundary, src = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(src, 'dqi_end')); sys.path.insert(0, os.path.join(src, 'dqi_math'))
import model as M
import confluent_model as C

d = np.load(snap)
nf = int(d['nfail'])
syn = d['syndromes']
q = d['q_' + boundary]
lanes = np.unpackbits(np.ascontiguousarray(q).view(np.uint8).reshape(q.shape[0], 32), axis=-1, bitorder='little')
L = syn.shape[0]

def model_words(S70):
    S = [0] + [int(x) for x in S70]
    G, Yd = C.data(S)
    P, flags = C.extractor_conf(Yd, 15, check_w=False)
    N, D = C.synthesis(P, flags)
    D = list(D) + [0] * (36 - len(D)); N = list(N) + [0] * (35 - len(N))
    return N, D, P, flags

words = {}
for lane in range(L):
    try:
        N, D, P, flags = model_words(syn[lane])
    except Exception as ex:
        print('lane', lane, 'model failure', ex)
        N, D = [0] * 35, [0] * 36
    for k, w in enumerate(N):
        words.setdefault(f'N{k}', []).append(w)
    for k, w in enumerate(D):
        words.setdefault(f'D{k}', []).append(w)
ctrl = slice(nf, L)
# index qubits by their control-lane bit vector
key = {}
for qi in range(lanes.shape[0]):
    key.setdefault(lanes[qi, ctrl].tobytes(), []).append(qi)
found, missing = {}, []
for name, vals in words.items():
    vals = np.array(vals)
    for bit in range(12):
        vec = ((vals >> bit) & 1).astype(np.uint8)
        hit = key.get(vec[ctrl].tobytes())
        if hit:
            found[(name, bit)] = hit
        else:
            missing.append((name, bit))
print(f'boundary {boundary}: located {len(found)} of {len(words)*12} model bits; missing {len(missing)}')
if missing:
    print('missing words:', sorted({m[0] for m in missing}))
# failing-lane comparison at located qubits
for lane in range(nf):
    bad = []
    for (name, bit), qs in found.items():
        want = (words[name][lane] >> bit) & 1
        got = lanes[qs[0], lane]
        if want != got:
            bad.append(name)
    print(f'failing lane {lane}: {len(set(bad))} words differ from the model: {sorted(set(bad))[:20]}')
