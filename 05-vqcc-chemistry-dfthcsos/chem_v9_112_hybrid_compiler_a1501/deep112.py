# SPDX-License-Identifier: Apache-2.0
"""Optional extended one-product search. Retain the incumbent on any tie."""

from reproduce import (
    sys,
    ends,
    read_table,
    get,
    leader,
    codec,
    verify,
    save,
    ROOT,
    cached,
    summarize,
    D106,
)

if __name__ == "__main__":
    name = sys.argv[1]
    k = int(sys.argv[2])
    x, y = ends(read_table(get(name)), k)
    e, m = leader(x ^ y, seed=112, speed=6, terminal=True, trace=True)
    raw = codec.encode_kmb(e.ops)
    v = verify(raw, x, y, seed=612 + k)
    r = m | v | dict(engine="terminal38", components=e.stats, steering_speed=6)
    save(ROOT / "fixtures" / f"{name}_{k}_deep.kmb", raw, r)
    print(r, flush=True)
    path = ROOT / "families" / name / f"angle_k_{k}.kmb"
    old = cached(path, x, y)[1]
    if v["ccx"] < old["ccx"]:
        r["tournament"] = old["tournament"] | dict(deep_terminal=v["ccx"])
        save(path, raw, r)
        summarize(get(name), path.parent, D106 / "raw_replay.json")
