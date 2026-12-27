"""Upgraded 3|8 Sliding-Window Retimer for k in [0, 1, 5, 7, 11] (100% clean-from-source Full-XOR!).
Improvements over chem_astra_fullxor_sub3200/window.py:
  1. Dynamic greedy scheduling of remaining output products (always fires 0-creation outputs first,
     then 1-creation outputs, maximizing reuse before any eviction).
  2. Frequency-weighted future-need protection in choose_phi (always evicts directions with 0 future
     uses first, and protects most-reused future directions).
  3. Multi-seed + multi-protect + multi-prefix-source (initial38_23, 27, 30) search, keeping the
     minimum-CCX clean-from-source plan per loader!
"""
import json, sys, time
from pathlib import Path
from random import Random
import numpy as np

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_qromplan_sub243m")
SUB3200 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_fullxor_sub3200")
sys.path.insert(0, str(SUB3200))
import window as W  # noqa: E402
from banks import FREE, ALLH, NB, extract, wordcols  # noqa: E402
from synth import ALL, span, add, solve, mul, bits  # noqa: E402

GUARDED_W = np.load(SUB3200 / "guarded.npz")["angle_words"]


def build_opt(k, src_path, rng, limit=77, protect=6, dynamic=True, trim_prefix=None):
    outs, _, _ = extract(src_path)
    q, events = W.read_prefix(src_path)
    if trim_prefix is not None and len(events) > trim_prefix:
        # Replay only the first trim_prefix events from qbase!
        q = W.qbase.copy()
        new_ev = []
        for ev in events[:trim_prefix]:
            line, t, val = ev
            if t is not None:
                q[t] = val
            elif line.startswith("c "):
                toks = line.split()
                src_q = int(toks[1])
                for dst_q in map(int, toks[3:]):
                    q[dst_q] ^= q[src_q]
            elif line.startswith("m "):
                q.pop(int(line.split()[1]))
            new_ev.append(ev)
        events = new_ev

    assert len(q) <= 9 + limit
    maxlive = len(q) - 9

    def release(phi):
        hits = [j for j, x in q.items() if (x & phi).bit_count() & 1]
        assert hits and min(hits) >= 50 and max(hits) < 128
        t = hits[0]
        if len(hits) > 1:
            for j in hits[1:]:
                q[j] ^= q[t]
            events.append(["c " + str(t) + " > " + " ".join(map(str, hits[1:])), None, None])
        events.append([W.measure(q, t), None, None])

    def create(a, b, prod):
        t = next(i for i in range(50, 127) if i not in q)
        events.append([W.fmt(a, b, t), t, prod])
        q[t] = prod

    # Anchors to preserve quadratic-closure tower richness
    Q_inter = W.inter([*FREE, *W.quad], list(q.values()))
    S_f = span(FREE)
    Q_inter = [x for x in Q_inter if add(S_f, x, 0) is None]
    anchors = []
    S_f = span(FREE)
    for _ in range(120):
        if len(anchors) >= protect:
            break
        if not Q_inter:
            break
        x = mul(rng.getrandbits(len(Q_inter)), Q_inter)
        if add(S_f, x, 0) is None:
            anchors.append(x)

    rem = list(outs)
    products = []
    while rem:
        if dynamic:
            # Build fast span of current q
            S_q = {}
            for i_q, v_q in q.items():
                add(S_q, v_q, 1 << i_q)
            # Score each remaining output: 0 if both h,g in span(q), 1 if one in span(q), 2 if neither
            ready = []
            one_miss = []
            for idx_r, item in enumerate(rem):
                _, _, h, g, _ = item
                mh = solve(S_q, h) is None
                mg = solve(S_q, g) is None
                cost_r = int(mh) + int(mg)
                if cost_r == 0:
                    ready.append(idx_r)
                elif cost_r == 1:
                    one_miss.append(idx_r)
            if ready:
                pick = ready[0]
            elif one_miss:
                # Pick randomly among one_miss (or first)
                pick = one_miss[rng.randrange(len(one_miss))]
            else:
                pick = 0
            y, z, h, g, f = rem.pop(pick)
        else:
            y, z, h, g, f = rem.pop(0)

        # Future needs: put current (h, g) FIRST, then remaining outputs' (u, vv) ordered by closeness!
        ns = [h, g] + [v for _, _, u, vv, _ in rem for v in (u, vv)]
        for x in (h, g):
            if W.linear_lookup(q, x) is not None:
                continue
            if len(q) >= limit + 9:
                # Protect current (h, g) + anchors + future needs!
                release(W.choose_phi(list(q.values()), [h, g] + anchors + ns, []))
            try:
                create(*W.new_and(q, x, rng))
            except RuntimeError:
                return None, None
            maxlive = max(maxlive, len(q) - 9)
        a = W.linear_lookup(q, h) ^ solve(W.Lspan, y)
        b = W.linear_lookup(q, g) ^ solve(W.Lspan, z)
        t_out = next(bits(f)) + 11
        events.append([W.fmt(a, b, t_out, (f << 11) ^ (1 << t_out)), None, None])
        products.append((y, z, h, g, f))

    L_tower = W.chain(list(q.values()))
    if len(L_tower) != len(q) - 9:
        return None, None
    while L_tower:
        L_tower.pop()
        release(W.choose_phi(list(q.values()), L_tower, []))
    assert q == W.qbase

    # Refit exact linear layer against GUARDED_W!
    want = wordcols(GUARDED_W[:, 5 * k : 5 * k + 5] ^ (GUARDED_W[:, 5 * k - 5 : 5 * k] if k else 0))
    def high_lift(x):
        return sum(255 << (j * 8) for j in bits(x)) & ALL
    def low_lift(x):
        return x * sum(1 << (j * 8) for j in range(NB)) & ALL
    for y, z, h, g, f in products:
        val = (high_lift(h) ^ low_lift(y)) & (high_lift(g) ^ low_lift(z))
        for i in bits(f):
            want[i] ^= val
    S = {}
    for i, v in W.qbase.items():
        add(S, high_lift(v), 1 << i)
    for i, v in W.low.items():
        add(S, low_lift(v), 1 << i)
    copies = {}
    for j, (_, t, v) in enumerate(events):
        if t is not None:
            add(S, high_lift(v), 1 << (129 + j))
    linear = []
    for i, x in enumerate(want):
        a = solve(S, x)
        if a is None:
            return None, None
        for j in bits(a >> 129):
            copies.setdefault(j, []).append(i + 11)
        m = a & ((1 << 128) - 1)
        if (a >> 128) & 1 or m:
            linear.append(f"l {i+11}" + (" ~" if (a >> 128) & 1 else "") + " = " + " ".join(map(str, bits(m))))
    lines = ["plan 1", "sel 11", "words 5 7", "scratch 81"]
    for j, (s, t, v) in enumerate(events):
        lines.append(s)
        if j in copies:
            lines.append("c " + str(t) + " > " + " ".join(map(str, copies[j])))
    lines += linear + [f"e {i}" for i in range(49, 45, -1)]
    cost = sum(s.startswith("s ") for s in lines)
    return cost, ("\n".join(lines) + "\n", dict(k=k, ccx=cost, creations=cost - len(products) - 4, planes=len(products), protect=protect))


def main():
    out_dir = WORK / "win_opt"
    out_dir.mkdir(exist_ok=True)
    base_ccx = {0: 260, 1: 256, 5: 258, 7: 257, 11: 257}
    srcs = [SUB3200 / "initial38_23", SUB3200 / "initial38_27", SUB3200 / "initial38_30"]
    total_saved = 0
    summary = []
    for k in [0, 1, 5, 7, 11]:
        t0 = time.time()
        best = (9999, None, None)
        for src in srcs:
            p = src / f"angle_k_{k}.plan"
            for protect in (0, 2, 4, 6):
                for trim in (None, 30, 45, 60):
                    for sd in range(3):
                        cost, res = build_opt(k, p, Random(1000 * k + 100 * protect + 10 * sd + (trim or 0)),
                                              protect=protect, dynamic=True, trim_prefix=trim)
                        if cost is not None and cost < best[0]:
                            best = (cost, res[0], {**res[1], "src": src.name, "trim": trim, "seed": sd})
                            print(f"  k={k:2d} NEW BEST: {cost} CCX (creations={res[1]['creations']}, planes={res[1]['planes']}, src={src.name}, prot={protect}, trim={trim})", flush=True)
        saved = base_ccx[k] - best[0]
        total_saved += saved
        if best[1] is not None:
            (out_dir / f"angle_k_{k}.plan").write_text(best[1])
            summary.append(best[2])
        print(f"==> k={k:2d}: {base_ccx[k]} -> {best[0]} CCX (saved {saved:+d}) in {time.time()-t0:.1f}s", flush=True)
    print(f"\nTOTAL SAVED on 5 uncoded 3|8 loaders: {total_saved:+d} CCX (1288 -> {1288 - total_saved})", flush=True)
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
