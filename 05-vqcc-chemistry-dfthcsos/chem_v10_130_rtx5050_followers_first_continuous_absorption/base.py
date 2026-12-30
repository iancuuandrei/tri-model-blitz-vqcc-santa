# SPDX-License-Identifier: Apache-2.0
from guard import ROOT, peak, peak_commit
import sys, os, io, hashlib, time, json, gc
from pathlib import Path
import numpy as np

S = ROOT.parent
D100 = S / "chem_astra100_certify_gpu98_260m_allgreen"
D103 = S / "chem_v9_103_dynamic38_compiler"
D108 = S / "chem_v9_108_sub185_nonlinear_compiler"
D112 = S / "chem_v9_112_hybrid_compiler_a1501"
D115 = S / "chem_v9_115_j4_and_steered_cache_compiler"
OFF = S.parent / "data/official/verifiers"
sys.path[:0] = [
    str(p)
    for p in (
        ROOT,
        D103,
        D108,
        D112,
        OFF,
        ROOT.parents[2] / "00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/_km",
    )
]
import kickmix as km
from dfthcsos.scoreinfra import circuits as c
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1


def sha(x):
    return hashlib.sha256(x).hexdigest()


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def save(p, z):
    Path(p).write_text(json.dumps(z, indent=2, default=int))


def circ(p):
    return km.Circuit.from_file(io.BytesIO(Path(p).read_bytes()), "kmb")


def read(a):
    if a == 1219:
        return np.load("1219.npy")
    if a == 1473:
        p = D100 / "release/submission.npz"
        assert (
            sha(p.read_bytes())
            == "5556476401824e1a440e97cc3e8c0da11ebdc7808955be4f6a6d89624369d292"
        )
    else:
        z = load(D115 / "results.json")["inputs"][str(a)]
        p = Path(z["path"])
        assert sha(p.read_bytes()) == z["sha256"]
    with np.load(p) as data:
        w = data["angle_words"].astype("u1")
        assert w.shape == (a, 75) and w.max() < 128
        return w


def ends(a, k):
    w = read(a)
    return (w[:, 5 * k - 5 : 5 * k] if k else np.zeros((a, 5), "u1")), w[
        :, 5 * k : 5 * k + 5
    ]


def prev1219():
    z = load(D115 / "results.json")
    return [
        D115 / x
        for x in next(x for x in z["full_chains"] if x["A"] == 1219 and x["J"] == 5)[
            "circuits"
        ]
    ]


def model(shape, p=0, lam=46.95):
    R, B, C = shape
    m = SpinFreeData_V1(R, B, C, 76, 10, 7)
    o = m.outer_state_prep_qubit_cost()
    i = m.inner_state_prep_qubit_cost()
    ns = (75 + R * B).bit_length()
    q = (
        o["persistent"]
        + i["persistent"]
        + 35
        + max(o["temporary"], i["temporary"], 128 - ns - 35)
    )
    t = m.inner_state_prep() + m.outer_state_prep() + m.givens_rotations()
    import math

    return dict(
        shape=shape,
        ns=ns,
        A=76 + R * B,
        T_nl=t,
        Q=q,
        lam=lam,
        pass_cost=p,
        score=lam * (t + 2 * p) * q,
        limits={
            str(j): math.ceil((j * 1e6 / (q * lam) - t) / 2) - 1
            for j in (195, 200, 244, 250)
        },
    )


if __name__ == "__main__":
    for shape in [
        (9, 127, 45),
        (11, 127, 37),
        (24, 63, 24),
        (24, 63, 20),
        (32, 47, 20),
        (18, 63, 28),
        (20, 47, 26),
        (15, 63, 28),
        (15, 63, 34),
    ]:
        print(model(shape))
    paths = prev1219()
    for p in paths:
        assert sha(p.read_bytes()) == load(p.with_suffix(".json"))["verify"]["sha256"]
    print("start", peak(), peak_commit(), flush=True)
    cc = [circ(p) for p in paths]
    print("loaded", peak(), peak_commit(), flush=True)
    w, _, t = c.recover_words_from_circuits(
        cc,
        num_vectors=1219,
        num_angles=75,
        seed=121,
        shots_per_address=int(sys.argv[1]),
    )
    print(w.shape, t, sha(w.astype("u1").tobytes()), peak(), peak_commit())
    assert t == 7254
    np.save("1219.npy", w.astype("u1"))
    save(
        "recovery.json",
        dict(
            paths=[str(p) for p in paths],
            hashes=[sha(p.read_bytes()) for p in paths],
            t=t,
            word_sha=sha(w.astype("u1").tobytes()),
            seed=121,
            shots=int(sys.argv[1]),
            peak=peak(),
        ),
    )
