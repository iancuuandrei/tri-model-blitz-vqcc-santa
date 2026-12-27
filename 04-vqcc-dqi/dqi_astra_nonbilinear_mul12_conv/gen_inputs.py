# SPDX-License-Identifier: Apache-2.0
"""Write DQI test shots for kmbsim.exe using the UNMODIFIED official sampler.

The official verifier module is imported read-only from data/official/verifiers with a tiny stand-in for the
`kickmix` extension (only GF2Field(12) is needed by the sampler: modulus 0x1053, primitive element 2, which matches
kickmix.GF2Field(12) as queried in WSL).  Batches and seeds are derived exactly as verify() derives them, so for a
given circuit hash and salt the shots are the official ones.

Usage: python gen_inputs.py OUT.bin --circuit-sha HEX [--salt S] [--batches N] [--first B]
       python gen_inputs.py OUT.bin --seed INT [--batches N]
"""
import argparse, hashlib, struct, sys, types
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # .../04-google-quantum-vqcc
VER = ROOT / 'data' / 'official' / 'verifiers'


class GF2Field:
    def __init__(self, degree):
        assert degree == 12
        self.degree, self.modulus, self.primitive_element = 12, 0x1053, 2

    def mul(self, a, b):
        r = 0
        while b:
            if b & 1:
                r ^= a
            b >>= 1
            a <<= 1
            if a & 0x1000:
                a ^= 0x1053
        return r

    def pow(self, a, e):
        r = 1
        for _ in range(e):
            r = self.mul(r, a)
        return r


def load_official():
    km = types.ModuleType('kickmix')
    km.GF2Field = GF2Field
    sys.modules['kickmix'] = km
    sys.path.insert(0, str(VER))
    from dqi import verify_submission_dqi as V  # noqa: E402
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--circuit-sha')
    ap.add_argument('--salt', default='')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--batches', type=int, default=400)
    ap.add_argument('--first', type=int, default=0)
    a = ap.parse_args()
    V = load_official()
    spec = V.ProblemSpecDQI.benchmark_instance()
    tables = V.FieldTables(GF2Field(12))
    weight_probs = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    base_seed = V._initial_seed(a.circuit_sha, a.salt) if a.seed is None else a.seed
    nb_total = spec.num_shots // 256
    seeds = np.random.SeedSequence(base_seed, pool_size=8).generate_state(8 * nb_total, dtype=np.uint64).reshape(-1, 2, 4)
    with open(a.out, 'wb') as f:
        nshots = 256 * a.batches
        f.write(b'DQIB' + struct.pack('<4I', nshots, spec.n, spec.m, spec.degree))
        for i in range(a.first, a.first + a.batches):
            rng = np.random.default_rng(int.from_bytes(seeds[i, 0], 'little'))
            syn, mbuc, ph = V.sample_shots(spec, tables, rng, 256, weight_probs)
            rec = np.zeros((256, spec.n * 2 + spec.m * 2 + 1), np.uint8)
            rec[:, :spec.n * 2] = syn.astype('<u2').view(np.uint8).reshape(256, -1)
            rec[:, spec.n * 2:spec.n * 2 + spec.m * 2] = mbuc.astype('<u2').view(np.uint8).reshape(256, -1)
            rec[:, -1] = ph.astype(np.uint8)
            f.write(rec.tobytes())
    print('wrote', a.out, nshots, 'shots, base seed', hex(base_seed)[:18])


if __name__ == '__main__':
    main()
