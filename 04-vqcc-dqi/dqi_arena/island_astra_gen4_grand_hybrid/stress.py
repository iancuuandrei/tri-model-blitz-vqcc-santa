# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""Independent, fixed input probes for the DQI circuit. No official samples are reused."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import kickmix as km
import numpy as np
from dqi import verify_submission_dqi as official


def load_circuit(path):
    data = sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    return km.Circuit.from_file(io.BytesIO(data), format="kmb"), digest


def simulate(c, spec, syndromes, records, expected, seed):
    synd, ctrl, scratch = official.validate_registers(c, spec)
    synd, ctrl = km.array(synd), km.array(ctrl)
    shots = len(expected)
    sim = km.Simulator(batch_size=shots, seed=seed, debug_print=False, counting_operations=False)
    sim.use_same_registers_as(c)
    inputs = official.to_bits(syndromes, spec.degree)
    masks = official.to_bits(records, spec.degree)
    sim.write_across_shots(synd, inputs)
    sim.write_across_shots(ctrl, masks)
    sim.do(c)
    return {
        "syndrome_errors": (sim.read_across_shots(synd) ^ inputs).any(axis=0),
        "scratch_errors": sim.read_across_shots(scratch).any(axis=0),
        "mask_errors": (sim.read_across_shots(ctrl) ^ masks).any(axis=0),
        "phase_errors": sim.read_phase_flipped_across_shots() ^ np.asarray(expected, dtype=bool),
    }


def syndromes(spec, gf, errors):
    result = [0] * spec.n
    for pos, magnitude in errors.items():
        x = gf.pow(gf.primitive_element, pos)
        value = magnitude
        for i in range(len(result)):
            value = gf.mul(value, x)
            result[i] ^= value
    return result


def forced(gf, positions):
    # Barycentric weights: sum_j x_j^i / prod_{k!=j}(x_j+x_k) vanishes for i<d-1.
    xs = [gf.pow(gf.primitive_element, j) for j in positions]
    out = {}
    for j, x in zip(positions, xs):
        denom = x
        for y in xs:
            if x != y:
                denom = gf.mul(denom, x ^ y)
        out[j] = gf.invert(denom)
    return out


def stress(c, digest):
    spec = official.ProblemSpecDQI.benchmark_instance()
    gf = km.GF2Field(spec.degree)
    rng = np.random.default_rng(433109)
    output = {"sha256": digest, "seed": 433109, "groups": {}}

    def group(name, h, masks, expected, **extra):
        err = simulate(c, spec, np.array(h, dtype=np.int64), masks, expected, 123789)
        counts = {k: int(v.sum()) for k, v in err.items()}
        output["groups"][name] = dict(shots=len(expected), **counts, **extra)
        print(name, counts, file=sys.stderr, flush=True)

    h, expected = [], []
    masks = rng.integers(0, 4096, (256, spec.m), dtype=np.int64)
    for shot in range(256):
        weight = shot % 36
        pos = [0, 4094] if weight >= 2 else ([] if weight == 0 else [4094])
        if weight > 2:
            pos += list(map(int, rng.choice(np.arange(1, 4094), size=weight - 2, replace=False)))
        errors = dict(zip(pos, map(int, rng.integers(1, 4096, size=weight))))
        h.append(syndromes(spec, gf, errors))
        expected.append(sum((a & int(masks[shot, j])).bit_count() for j, a in errors.items()) % 2)
    group("all_weights", h, masks, expected, weights=[0, 35])

    def basis_group(name, errors, empty=None):
        positions = list(errors)
        if empty is not None:
            positions.append(empty)
        n = len(positions) * spec.degree
        masks = np.zeros((n, spec.m), dtype=np.int64)
        expected = []
        for j in positions:
            for i in range(spec.degree):
                masks[len(expected), j] = 1 << i
                expected.append((errors.get(j, 0) >> i) & 1)
        sy = syndromes(spec, gf, errors)
        group(
            name,
            [sy] * n,
            masks,
            expected,
            positions=positions,
            magnitudes=[errors.get(j, 0) for j in positions],
            leading_zero_moments=next((k for k, x in enumerate(sy) if x), spec.n),
        )

    sample = dict(zip([0, 4094] + list(range(2, 35)), map(int, rng.integers(1, 4096, 35))))
    basis_group("weight_35_basis", sample, 1)
    basis_group("isolated_zero", forced(gf, [0, 1]))
    basis_group("consecutive_zeros", forced(gf, [0, 1, 2]))
    # Hold the first two moments at zero while varying every support size.
    # Solve the two remaining equations with a 2 by 2 Vandermonde system.
    h, expected = [], []
    masks = rng.integers(0, 4096, (132, spec.m), dtype=np.int64)
    for shot in range(len(masks)):
        weight = 3 + shot % 33
        while True:
            positions = [int(x) for x in rng.choice(spec.m, size=weight, replace=False)]
            a, b = positions[:2]
            x = gf.pow(gf.primitive_element, a)
            y = gf.pow(gf.primitive_element, b)
            errors = dict(zip(positions[2:], map(int, rng.integers(1, 4096, weight - 2))))
            s0, s1 = syndromes(spec, gf, errors)[:2]
            u = gf.div(s1 ^ gf.mul(y, s0), x ^ y)
            v = u ^ s0
            if u and v:
                errors[a], errors[b] = gf.div(u, x), gf.div(v, y)
                sy = syndromes(spec, gf, errors)
                assert sy[0] == sy[1] == 0
                if sy[2]:
                    break
        h.append(sy)
        expected.append(
            sum((value & int(masks[shot, j])).bit_count() for j, value in errors.items()) % 2
        )
    group("double_zero_all_weights", h, masks, expected, weights=[3, 35])

    # Interior gap, outside the initial cubic rule. Mimic a single point
    # for the first four moments, then deviate at the fifth.
    positions = [4, 9, 18, 30]
    xs = [gf.pow(gf.primitive_element, j) for j in positions]
    beta = gf.pow(gf.primitive_element, 3)
    interior = {}
    for j, x in zip(positions, xs):
        mag = gf.invert(x)
        for y in xs:
            if x != y:
                mag = gf.mul(mag, gf.div(beta ^ y, x ^ y))
        interior[j] = mag
    sy = syndromes(spec, gf, interior)
    assert sy[:4] == [gf.pow(beta, i) for i in range(4)] and sy[4] != gf.pow(beta, 4)
    basis_group("interior_gap_probe", interior)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", default="dqi_gen4_grand_hybrid.kmb")
    args = parser.parse_args()
    print(json.dumps(stress(*load_circuit(args.file)), indent=2))
