# SPDX-License-Identifier: Apache-2.0
"""Emit from #112. Defer native simulation to a complete 64-shot official family run."""

from compile122 import *
from follow112 import staged


def emit(n, k, a, p):
    x, y = ends(a, k)
    dst = p / f"angle_k_{k}.kmb"
    if dst.exists() and dst.with_suffix(".json").exists():
        r = json.loads(dst.with_suffix(".json").read_text())
        if r["sha256"] == sha(dst) and r["delta_sha256"] == hc.sha((x ^ y).tobytes()):
            return
    start = time.monotonic()
    _, fan, _, _, _ = hc.model(x ^ y)
    if len(fan) > 30:
        e, meta = staged(x ^ y, 112, stream=True)
        raw = hc.codec.encode_kmb(e.ops)
    else:
        raw, meta = hc.dynamic(x, y, 112, speed=2)
        cost = sum(meta["components"].values())
        alt, prices = hc.candidates47(x ^ y, cost, trials=3)
        if alt:
            raw, meta = alt
        meta.update(tournament=prices)
    nq, nb, ops = hc.codec.decode_kmb(raw)
    assert nq <= 128 and hc.codec.encode_kmb(ops) == raw
    hc.w.prove(ops, x ^ y)
    m = hc.w.mutations(ops, x ^ y)
    ccx = sum(g[0] == "CCX" for g in ops)
    assert not any(g[0] in ("CCZ", "Z_POW") for g in ops)
    rec = meta | dict(
        nq=nq,
        nb=nb,
        ccx=ccx,
        z_pow=0,
        ops=len(ops),
        sha256=hc.sha(raw),
        delta_sha256=hc.sha((x ^ y).tobytes()),
        formal_arbitrary_z=True,
        mutations_total=m,
        mutations_rejected=m,
        peak_rss=peak(),
        elapsed=time.monotonic() - start,
    )
    save(dst, raw, rec)
    print(n, k, ccx, meta["engine"], peak(), round(rec["elapsed"], 2), flush=True)


def execute(n):
    p, a = base(n)
    for k in range(15):
        emit(n, k, a, p)
        gc.collect()


if __name__ == "__main__":
    for n in sys.argv[1:]:
        execute(n)
