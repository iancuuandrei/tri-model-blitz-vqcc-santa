# SPDX-License-Identifier: Apache-2.0
"""Independent static recolouring, source-window rank witnesses and a seven-product divider kernel."""

from build import *
import core, front, bm, h1, stream, endpoint
import collections, heapq


def recolour(p):
    # All named register qubits remain reserved. Scratch intervals end at each
    # unconditional HMR and at the final use of that scratch id.
    data = p.read_text().splitlines()[23:]
    final = {}
    for i, line in enumerate(data):
        for w in line.split()[1:]:
            if w.startswith("q"):
                final[int(w[1:])] = i
    live = {i: i for i in range(22)}
    free = []
    next_id = 22
    depth = 0
    peak = 0
    sites = []
    count = 0
    changes = 0
    charge = collections.Counter()
    for i, line in enumerate(data):
        g, *args = line.split()
        ids = [int(w[1:]) for w in args if w.startswith("q")]
        for v in ids:
            if v not in live:
                count += 1
                if free:
                    live[v] = heapq.heappop(free)
                else:
                    live[v] = next_id
                    next_id += 1
            if live[v] != v:
                changes += 1
        assert len(set(live.values())) == len(live)
        if g in ("CCX", "CCZ", "CSWAP"):
            charge["guarded" if depth or "if" in args else "direct"] += 1
        if len(live) > peak:
            peak = len(live)
            sites = []
        if len(live) == peak:
            sites.append(i)
        for v in ids:
            if v >= 22 and (i == final[v] or (depth == 0 and g == "HMR" and "if" not in args)):
                heapq.heappush(free, live.pop(v))
        depth += int(g == "PUSH_CONDITION") - int(g == "POP_CONDITION")
    assert not depth and len(live) == 22 and peak == next_id
    return dict(
        kmx=sha(p),
        declared=1 + max(final),
        intervals=count,
        maximum_simultaneous=peak,
        greedy_width=next_id,
        peak_operations=len(sites),
        first_peak=sites[0],
        references_recoloured=changes,
        counts=charge,
    )


def gf_rank(columns):
    piv = {}
    for col in columns:
        q = int.from_bytes(np.packbits(col), "little")
        while q:
            i = q.bit_length() - 1
            if i not in piv:
                piv[i] = q
                break
            q ^= piv[i]
    return len(piv)


def windows():
    # Record adder boundaries in the emitted IR, then check against the
    # exact raw generated file before simulating a deterministic witness set.
    refs = []
    pointer = []
    original = core.plus

    def saved(c, src, tgt, cin=None, extra=()):
        if not pointer:
            pointer.append(c.ops)
        i = len(c.ops)
        original(c, src, tgt, cin, extra)
        if c.ops is pointer[0] and c.tags[-1][1] in ("DIV1", "DIV2", "BM", "BM_TAIL"):
            refs.append((i, len(c.ops), c.tags[-1][1], list(tgt), list(src), cin))

    for mod in (core, front, bm, h1, stream):
        mod.plus = saved
    try:
        c, _ = make(json.loads((ROOT / "analysis/oriented135.json").read_text()))
    finally:
        for mod in (core, front, bm, h1, stream):
            mod.plus = original
    assert K.kmx_text(c, list(range(22))).encode() == (ROOT / "output/parent.kmx").read_bytes()
    x = np.r_[np.arange(1, 257), np.random.default_rng(42).integers(257, 3133453, 8192)]
    sim = K.Sim(len(x), 36, seed=167)

    class Zero:
        @staticmethod
        def integers(a, b, n):
            return np.zeros(n, dtype=bool)

    sim.rng = Zero()
    sim.set_word(range(22), x)
    start = 0
    rows = []
    for i, j, tag, tgt, src, cin in refs:
        sim.run(c.ops[start:i])
        inputs = [np.ones(len(x), bool)] + list(sim.q.copy())
        before = gf_rank(inputs)
        sim.run(c.ops[i:j])
        start = j
        floor = gf_rank(inputs + list(sim.q[tgt])) - before
        price = c.toffolis_exp(c.ops[i:j])
        # Give the inverse even the forward value of a digit measured before
        # replay. A surplus input can only lower this per-window bound.
        rev_inputs = [inputs[0]] + list(sim.q)
        reverse_floor = gf_rank(rev_inputs + [inputs[1 + t] for t in tgt]) - gf_rank(rev_inputs)
        reverse_price = c.toffolis_exp(c.rev(c.ops[i:j]))
        assert floor == price and reverse_floor <= reverse_price
        rows.append(
            dict(
                stage=tag,
                cut=[i, j],
                width=len(tgt),
                products=price,
                rank_increase=floor,
                inverse_products=reverse_price,
                inverse_rank_increase=reverse_floor,
            )
        )
    assert len(rows) == 56
    # Visit the actual reverse windows of the same compiled source. Their
    # indices are determined by the length of the mirrored prefix. In BM,
    # reg[23] is unavailable during most reverse steps. Check that removing
    # this column never invalidates the more permissive rank witness above.
    for win, (i, j, tag, tgt, *_rest) in zip(reversed(rows), reversed(refs)):
        sub = c.rev(c.ops[i:j])
        a = len(c.ops) - len(c.rev(c.ops[:j]))
        b = a + len(sub)
        assert start <= a and sub == c.ops[a:b]
        sim.run(c.ops[start:a])
        bank = [np.ones(len(x), bool)] + list(sim.q.copy())
        sim.run(sub)
        rank = gf_rank(bank + list(sim.q[tgt])) - gf_rank(bank)
        assert win["inverse_rank_increase"] <= rank <= win["inverse_products"]
        win.update(inverse_cut=[a, b], inverse_rank_increase=rank)
        start = b
    sim.run(c.ops[start:])
    assert np.array_equal(sim.get_word(range(22)), x)
    assert not np.any(sim.q[22:])
    # The unconditional controlled Z at k=10 belongs to the target phase.
    assert np.array_equal(sim.sign.astype(bool), x < 4), x[sim.sign.astype(bool)]
    totals = {
        key: sum(w[key] for w in rows)
        for key in ("products", "rank_increase", "inverse_products", "inverse_rank_increase")
    }
    totals["maximum_savings_at_fixed_cuts"] = (
        totals["products"]
        - totals["rank_increase"]
        + totals["inverse_products"]
        - totals["inverse_rank_increase"]
    )
    totals["other_gates_unchanged_toffoli_floor"] = (
        c.toffolis_exp() - totals["maximum_savings_at_fixed_cuts"]
    )
    return dict(
        window_totals=totals,
        witness_count=len(x),
        rng="NumPy default_rng(42), integers(257,3133453,8192) preceded by 1 through 256",
        rows=rows,
    )


def kernel():
    # Nine-bit signed add window, six variable divisor bits, one sign.
    # Enumerate (sign, divisor, entire window). The inverse has a full bank.
    c = Tape(28)
    c.tag("DIV7")
    tgt = list(range(9))
    v = list(range(9, 15))
    sign = 15
    row(c, sign, [ONE] + v + [ONE], tgt)
    x = np.arange(65536, dtype=np.int64)
    s = K.Sim(len(x), 28, seed=71)
    s.set_word(range(16), x)
    before = s.q.copy()
    d = 129 + 2 * ((x >> 9) & 63)
    s.run(c.ops)
    assert np.array_equal(s.get_word(tgt), (x + np.where(x >> 15, d, -d)) & 511)
    assert np.array_equal(s.q[9:], before[9:])
    orig = [np.ones(len(x), bool)] + list(before)
    floor = gf_rank(orig + list(s.q[tgt])) - gf_rank(orig)
    back = c.rev(c.ops)
    assert floor == c.toffolis_exp(c.ops) == c.toffolis_exp(back) == 7
    s.run(back)
    assert np.array_equal(before, s.q) and not s.sign.any()
    c.ops.extend(back)
    demo = ROOT / "analysis/row7.kmx"
    demo.write_text(K.kmx_text(c, list(range(16))), encoding="ascii", newline="\n")
    return dict(
        assignments=len(x),
        lower_bound=floor,
        forward=7,
        undo=7,
        divisor="129+2v",
        variable_bits=6,
        roundtrip_sha256=sha(demo),
    )


if __name__ == "__main__":
    data = windows()
    data["kernel"] = kernel()
    data["recolour"] = [recolour(ROOT / folder / "invsqrt.kmx") for folder in ("output", "q35b")]
    table = collections.Counter(
        (w["stage"], w["products"], w["rank_increase"]) for w in data["rows"]
    )
    print(table, data["kernel"], data["recolour"])
    (ROOT / "analysis/audit.json").write_text(json.dumps(data, indent=2) + "\n")
