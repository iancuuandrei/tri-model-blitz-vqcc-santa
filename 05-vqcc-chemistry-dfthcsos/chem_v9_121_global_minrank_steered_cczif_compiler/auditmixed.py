# SPDX-License-Identifier: Apache-2.0
from mixed import *
from audit import fixture, decode
from benchmark import isolated


def audit(name):
    if (ROOT / name / "audit.json").is_file():
        return
    f = ROOT / "pool" / f"{name}.kmb"
    m = load(f.with_suffix(".json"))
    x, y, ops, expected = replay(*m["config"])
    assert m == expected | dict(peak=m["peak"])
    assert kc.encode_kmb(ops, ns=(len(x) - 1).bit_length()) == f.read_bytes()
    fixture(name, x, y, ops, m, strict=len(x) != 1216)


if __name__ == "__main__":
    for name in [
        "exact44248",
        "control44248",
        "full1219",
        "control1219",
        "steer1219",
    ] + [f"steer{a}_{r}" for a in [1016, 1021] for r in [16, 20, 24, 30]]:
        audit(name)
    x, y = ends(1219, 0)
    y = y & 63
    y ^= (y & 32) << 1
    p = D115 / "steered/1219_J5_r30_K0/angle_k_0.kmb"
    z = load(p.with_suffix(".json"))
    w = read(1219) & 63
    w ^= (w & 32) << 1
    assert (
        sha(w.tobytes()) == z["table_sha256"]
        and sha(p.read_bytes()) == z["verify"]["sha256"]
    )
    isolated("projection115", p, x, y, dict(table_sha=z["table_sha256"]))
