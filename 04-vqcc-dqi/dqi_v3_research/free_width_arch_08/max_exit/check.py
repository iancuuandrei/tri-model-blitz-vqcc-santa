# SPDX-License-Identifier: Apache-2.0
r"""Only a word experiment for the council's bounded RS task.

Run from this directory via python -I -B ..\guard.py check.py.
Arrays use increasing X except for ports and explicitly reversed slices.
Costed interpolation is a projection. Tests use coefficient arithmetic.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eight as j
from involution import F, end, detect
import json
from functools import lru_cache

np, mul, I, eq = j.np, j.mul, j.I, j.eq
HERE = Path(__file__).resolve().parent
M_PRICE, I_PRICE = 42, 69


def lane_product(x, y):
    """Product in one parity lane. Arrays supplied already split by parity."""
    if not len(x) or not len(y):
        return x[:0]
    return j.prod(x, y)


def weight(a, d, y):
    """Short quotient for (D Y)' mod A, handling both parities of k."""
    k = len(y)
    assert 0 < k <= 35 and len(a) == k+1 and len(d) == 36
    ar, dr, yr = a[::-1], d[::-1], y[::-1]
    eps = 1 - k % 2
    z = j.blank(k+34, y.shape[1])
    # z initially represents the reversal of (DY)' at declared degree k+33.
    for i in range(2):
        shift = i + (eps ^ i)
        p = lane_product(dr[i::2], yr[eps ^ i::2])
        z[shift:shift+2*len(p):2] ^= p
    assert not z[1-eps::2].any()
    w = j.S[z[eps::2]]
    h = j.ag.solve(w, ar, 17)
    v = j.sq(h)
    q = j.blank(34, y.shape[1])
    for i in range(2):
        part = q[eps+i::2]
        n = len(part)
        part[:] = j.prod(ar[i:2*n:2], v[:n])[:n]
    z ^= j.prod(ar, q)
    assert not z[:34].any()
    return z[34:][::-1], w


def odd(a, b):
    """sqrt((ab)') as a polynomial, with increasing X."""
    if not len(b):
        return b
    x = lane_product(a[::2], b[1::2])
    y = lane_product(a[1::2], b[::2])
    return j.S[j.plus(x, y)]


def pivot_witness(a, b, pad, expected):
    """Peel up to two actual factors from the rows alone, including jumps."""
    todo = [(a, b, np.arange(a.shape[1]))]
    ans = j.blank(len(expected), a.shape[1])
    count = j.collections.Counter()
    for _ in range(2):
        pending = []
        for x, y, ids in todo:
            for t, sub in j.groups(j.degree(y)):
                assert t >= 0
                ix = ids[sub]
                u = y[:t+1, sub]
                f, v = j.divide_one(x[:, sub], u)
                c = j.S[j.prod(pad, f)[1::2]]
                z = j.prod(c, u)
                ans[:len(z), ix] ^= z
                count["steps"] += len(ix)
                count["jumps"] += (len(f)>2)*len(ix)
                if t:
                    pending.append((u, v, ix))
                else:
                    assert (u == 1).all()
        todo = pending
    for x, y, ids in todo:
        r = odd(j.prod(pad, x), y)
        ans[:len(r), ids] ^= r
    eq(ans, expected)
    count["rows"] = a.shape[1]
    return count


@lru_cache(None)
def tri(n):
    if n <= 1:
        return 0
    return n-1+min(tri(i)+tri(n-i) for i in range(1, n))


def chain(n):
    # Pair C_n, C_(n-1). The first quotient is copied.
    return (n*(n+3)//2-2) if n else 0


def descent(n):
    # From degrees (n,n-1) stop as soon as the second row is a constant.
    return n*(n-1)//2+3*(n-1)


def cutprice(n, h):
    # h quotients from 2h leading words of each row. Recover two columns
    # using the inverse 2x2 transfer. Two leads of the first column are known.
    assert 2 <= h <= n//2
    return 3*h+h*h-1+chain(h)+chain(h-1)+4*(n-h)-2


@lru_cache(None)
def plan(n, scaled=True):
    """Enumerate zero or one prefix block and all final junctions."""
    if n == 1:
        return dict(n=1, block=0, left=0, quotients_M=0, synthesis_M=0,
                    M=0, I=int(scaled), sequential_M=0)
    t = n-1
    seed = 2 if scaled else 0
    options = []
    for h in (0, *range(2, n//2+1)):
        get = (cutprice(n, h) if h else 0)+descent(n-h)
        for left in range(max(1, h), t+1):
            right = t-left
            # Reuse the first row of the transfer from the compressed block.
            build = chain(left)-chain(h)+chain(right)
            if right:
                build += t+1
                if left > 1 and (right > 1 or scaled):
                    build += t-1
                build += seed
            elif scaled:
                build += (n if h else 2)
            options.append((get+build, h, left, get, build))
    cost, h, left, get, build = min(options)
    return dict(n=n, block=h, left=left, quotients_M=get, synthesis_M=build,
                M=cost, I=n-1+int(scaled), sequential_M=descent(n)+chain(t)+seed)


def pair(factors, scale=None):
    """Row [C(q1..qs), C(q1..q{s-1})], optionally divided by the last gcd."""
    u = factors[0]
    v = j.homogeneous(u.shape[1])
    if scale is not None:
        u, v = mul(u, scale), scale[None]
    return extend(u, v, factors[1:])


def extend(u, v, factors):
    for f in factors:
        w = j.prod(f, u)
        w[:len(v)] ^= v
        u, v = w, u
    return u, v


def linear_step(a, b):
    """Divide in X. Only the two top words of each row enter the quotient."""
    r = I[b[-1]]
    high = mul(a[-1], r)
    low = mul(a[-2] ^ mul(high, b[-2]), r)
    return np.stack((low, high))


def block(a, b, h):
    """Use a truncated Euclidean prefix. Inputs to the head use decreasing X."""
    x = a[-2*h:][::-1]
    y = b[-2*h:][::-1]
    ok = np.ones(a.shape[1], bool)
    fs = []
    for i in range(h):
        ok &= y[0] != 0
        f = linear_step(x[::-1], y[::-1])
        fs.append(f)
        if i+1 < h:
            r = x[2:] ^ mul(f[1], y[2:]) ^ mul(f[0], y[1:-1])
            x, y = y[:-2], r
    # Product M(f1)...M(fh) = ((u,v),(s,t)), inverse = ((t,v),(s,u)).
    u, v = pair(fs)
    s, t = pair(fs[1:])
    x1 = j.plus(j.prod(t, a), j.prod(v, b))
    y1 = j.plus(j.prod(s, a), j.prod(u, b))
    n = len(b)-h
    assert not x1[n+1:, ok].any() and not y1[n:, ok].any()
    eq(x1[n-1:n+1, ok], y[::-1, ok])
    return x1[:n+1], y1[:n], u, v, ok


def gaps(a, b):
    """Independent degree routing for the exceptional cases. Actual last g, not 1.
    Count a direct coefficient fallback: schoolbook division plus one cofactor."""
    n, m = b.shape
    out = j.blank(n, m)
    u, v = a[:0], j.homogeneous(m)
    todo = [(a, b, u, v, np.arange(m))]
    op = j.collections.Counter()
    while todo:
        x, y, p, q, ids = todo.pop()
        for d, sub in j.groups(j.degree(y)):
            assert d >= 0
            ix = ids[sub]
            if not d:
                out[:len(q), ix] = mul(q[:, sub], I[y[0, sub]])
                op["M"] += len(q)*len(ix)
                op["I"] += len(ix)
                continue
            z = y[:d+1, sub]
            f, r = j.divide_one(x[:, sub], z)
            w = j.prod(q[:, sub], f)
            w[:len(p)] ^= p[:, sub]
            op["M"] += len(f)*(d+1+len(q))*len(ix)
            op["I"] += len(ix)
            todo.append((z, r, q[:, sub], w, ix))
    return out, op


def reciprocal(a, b, scaled=True):
    """One modular inverse. Keep factors only inside this call, never across ports."""
    n, width = b.shape
    p = plan(n, scaled)
    h, left = p["block"], p["left"]
    ok = np.ones(width, bool)
    x, y = a, b
    if h:
        x, y, u, v, ok = block(a, b, h)
    fs = []
    for _ in range(n-h-1):
        ok &= y[-1] != 0
        f = linear_step(x, y)
        r = x[:-2] ^ mul(f[0], y[:-1])
        if len(y) > 2:
            r[1:] ^= mul(f[1], y[:-2])
        x, y = y, r
        fs.append(f)
    g = y[0]
    ok &= g != 0
    if not scaled:
        assert ok.all() and (g == 1).all()
    scale = I[g] if scaled else None
    if n == 1:
        out = scale[None] if scaled else j.homogeneous(width)
    elif left == n-1:
        if h:
            val, _ = extend(u, v, fs)
            out = mul(val, scale) if scaled else val
        else:
            out, _ = pair(fs, scale)
    else:
        cut = left-h
        if h:
            u, v = extend(u, v, fs[:cut])
        else:
            u, v = pair(fs[:cut])
        s, t = pair(fs[cut:][::-1], scale)
        out = j.prod(u, s)
        out[:n-2] ^= j.prod(v, t)
    op = j.collections.Counter(calls=width, regular=j.pop(ok), fallback=j.pop(~ok),
                               g_ne_1_regular=j.pop(ok & (g != 1)))
    if not ok.all():
        out[:, ~ok], extra = gaps(a[:, ~ok], b[:, ~ok])
        op.update(extra)
    return out, op


def fw(raw, stats):
    """Only the raw terminal 71 words. The observer never modifies the result."""
    out = j.blank(71, raw.shape[1])
    active = j.degree_code(raw[1:])
    for k, sel in j.groups(active):
        a0, b0, r = j.ag.decode(raw[:, sel], k)
        assert not r.any()
        a, b = a0[::-1], b0[::-1]
        d = j.prod(F[k], a)
        out[:36, sel] = d
        if not k:
            continue
        w, root = weight(a, d, b)
        y, op = reciprocal(a, w)
        stats["forward"].update(op)
        out[36:, sel] = j.prod(F[k], y)
        # Separate witness: peel the last two factors independently from (A,B).
        stats["last_two"].update(pivot_witness(a, b, F[k], root[::-1]))
    return out


def bw(out, stats):
    """Only D and K. The common public divisibility chain recovers k."""
    raw = j.blank(71, out.shape[1])
    active = detect(out[:36])
    for k, sel in j.groups(active):
        d = out[:36, sel]
        a, rem = j.stress.divide(d, F[k])
        y, yr = j.stress.divide(out[36:, sel], F[k])
        assert not rem.any() and not yr.any()
        b = y
        if k:
            w, _ = weight(a, d, y)
            b, op = reciprocal(a, w)
            stats["back"].update(op)
        raw[:2*k+1, sel] = j.ag.encode(a[::-1], b[::-1], b[:0])
    return raw, active


@lru_cache(None)
def inv52(n):
    """Price a prefix of 1/d via u=d*u^2 for deg(d)=35."""
    if n == 1:
        return 0, 0
    opts = []
    for h in range((n+1)//2, n):
        cost = inv52(h)[0]
        for parity in (0,1):
            idx = range(h+(h-parity)%2, n, 2)
            if not idx:
                continue
            lo, hi = max(0, idx[0]//2-17), idx[-1]//2
            direct = sum(min(18, i//2+1) for i in idx)
            cost += min(direct, hi-lo+len(idx))
        opts.append((cost, h))
    return min(opts)


def expand_inverse(d, n):
    if n == 1:
        return I[d[:1]]
    h = inv52(n)[1]
    u = expand_inverse(d, h)
    w = j.cut(u, n)
    u2 = j.sq(u)
    for parity in (0,1):
        start = h+(h-parity)%2
        if start < n:
            w[start::2] = j.prod(d[parity::2], u2)[start//2:(n+1-parity)//2]
    return w


def trace_return(out):
    """Independent word inverse straight to the original 70 moments.
    Fixed sizes. No degree detection, no scale from earlier and no B.
    This calculation does NOT give a reversible low-width overwrite schedule.
    """
    d = out[:36][::-1]
    k = out[36:]
    eo = j.prod(d[::2], d[1::2])
    u = expand_inverse(d, 52)
    trace = j.blank(104, d.shape[1])
    trace[0] = 1  # 35 modulo 2
    trace[1::2] = j.prod(eo, j.sq(u))[:52]
    for i in range(1,52):
        trace[2*i] = j.sq(trace[i])
    return j.prod(k[::-1], trace)[34:104]


def rank_join(sample):
    x = np.hstack(sample)
    assert x.shape == (141,2048)
    d, k, s = x[:36], x[36:71], x[71:]
    return dict(sample="Every 50th weighted case, starting at index 0",
                rows=x.shape[1], sample_sha256=j.sha(j.canonical_bytes(x)),
                D_K=end.rank(x[:71]), D_and_70_moments=end.rank(np.vstack((d,s))),
                D_K_and_70_moments=end.rank(x), D_and_35_moments=end.rank(np.vstack((d,s[:35]))))


def direct_ledger(room, regular_forward):
    old = j.rec6("recent")["VERIFIED"]["sites"]
    prefix = j.rec7("combined")["VERIFIED"]["prefix"]
    side = [prefix["forward_T"], prefix["return_T"]]
    for m in range(9,35,2):
        for part in ("port","rows_E"):
            for i, key in enumerate(("inside_fwd","inside_back")):
                side[i] += old[str(m)][part][key]
    assert sum(side) == 148858
    rank = 24*sum(range(9,35,2))
    assert rank == 6552
    n, steps = 52, []
    while n > 1:
        cost, h = inv52(n)
        steps.append([n,h,cost-inv52(h)[0]])
        n = h
    ms = 35+inv52(52)[0]+86+104
    cost = M_PRICE*ms+I_PRICE
    total = sum([side[0],rank,regular_forward,cost])
    return dict(trace_M=ms, inverse52_M=inv52(52)[0], inverse52_tree=steps,
                I=1, eo_M=35, odd_trace_M=86, hankel_M=104, trace_only_T=cost,
                combined_terminal_plus_moments_T=cost+regular_forward,
                port_and_pivot_forward_with_prefix_T=side[0], displaced_return_with_prefix_T=side[1],
                separate_chart_floor_forward_T=rank, subtotal_T=total,
                headroom_for_all_omissions_T=room["total_beyond_Chien"]-total,
                scope="Asymmetric word route. Replaces all of the reverse traversal, not an additional credit against both senses. No schedule to erase or overwrite the locator.")


def terminals():
    baseline = j.rec6("involution")["VERIFIED"]["cohorts"]
    results, sample = {}, []
    for name in ("weighted", "historical", "directed"):
        stats = {key:j.collections.Counter() for key in ("forward","back","last_two")}
        hashes = j.Hs("raw", "D_K", "return", "moments")
        hist = np.zeros(36, np.int64)
        for pos, ref in j.batches6(name, 4096):
            # Reference-only fixture builder. Neither algorithm has access to ref.
            z, k = end.finish_raw(ref)
            out = fw(z, stats)
            moments = trace_return(out)
            eq(moments, ref["S"])
            if name == "weighted":
                sl = slice((-pos)%50, None, 50)
                sample.append(np.vstack((out[:, sl], moments[:, sl])))
            returned, k2 = bw(out, stats)
            eq(k, k2)
            eq(z, returned)
            eq(out[35], z[0])
            hist += np.bincount(k, minlength=36)
            for h, x in zip(hashes.values(), (z, out, returned, moments)):
                h.update(j.canonical_bytes(x))
        dig = j.hexes(hashes)
        for key in ("raw","D_K"):
            assert dig[key] == baseline[name]["hashes"][key], (name, key, dig[key])
        assert dig["return"] == dig["raw"]
        assert dig["moments"] == j.rec5("raw35")["VERIFIED"]["cohorts"][name]["input"]
        n = int(hist.sum())
        assert n == baseline[name]["rows"]
        assert stats["forward"]["calls"] == stats["back"]["calls"] == n-hist[0]
        results[name] = dict(rows=n, empty=int(hist[0]), padded=int(hist[:-1].sum()),
            nonempty_nonlinear_pad=int(hist[1:34].sum()), degree_hist=hist.tolist(),
            errors=0, sha256=dig, **stats)
        print("VERIFIED terminal", name, n, str(stats), flush=True)
    return results, rank_join(sample)


def project(a, b, n):
    """V/A from the two live rows. No derivative or squarefree assumption."""
    v, op = reciprocal(a[::-1], b[::-1], False)
    assert not op["fallback"]
    return j.ag.solve(j.cut(v[::-1], n), a, n)


def window_forward(a, b, t):
    m = len(b)
    seq = project(a, b, 2*m+8)
    e = j.prod(a[:8], seq[2*m:] ^ t)[:8]
    d, q = a, b
    for _ in range(4):
        d, q, e = j.ag.forward(d, q, e, 1)
    assert not len(e)
    return d, q


def window_return(d, q):
    n = len(q)
    t = project(d, q, 2*n)[-8:]
    a, b = d[::-1], q[::-1]
    for _ in range(4):
        _, old = j.divide_one(a, b)
        a, b = b, old
    return a[::-1], b[::-1], t


def windows():
    result = {}
    for m in j.WINDOWS:
        tags = j.Hs("port", "out", "returned")
        count = j.collections.Counter()
        for pos, ref, sel, a, b, t, dref, qref in j.batches8(m):
            # Test harness: inactive data really contain (1,S). Only active
            # packets are handed to the nonlinear routine. The rest bypasses.
            n = len(sel)
            live = np.vstack((j.homogeneous(n), ref["S"]))
            live[:2*m+9, sel] = np.vstack((a, b, t))
            inp = np.vstack((live, sel, mul(sel.astype(np.int32), I[live[0]])))
            out = inp.copy()
            back = out.copy()
            if sel.any():
                d, q = window_forward(a, b, t)
                eq(d, dref)
                eq(q, qref)
                out[:2*m+9, sel] = np.vstack((d, q))
                out[-1, sel] = I[d[0]]
                back = out.copy()
                raw = out[:, sel]
                a1, b1, t1 = window_return(raw[:m+5], raw[m+5:2*m+9])
                back[:2*m+9, sel] = np.vstack((a1, b1, t1))
                back[-1, sel] = I[a1[0]]
            eq(inp, back)
            eq(out[:, ~sel], inp[:, ~sel])
            eq(out[2*m+9:72], inp[2*m+9:72])
            count["rows"] += n
            count["active"] += j.pop(sel)
            count["off"] += j.pop(~sel)
            count["low_X_zero_active"] += j.pop(a[-1] == 0)
            for h, x in zip(tags.values(), (inp, out, back)):
                h.update(j.canonical_bytes(x))
        assert count["rows"] == 103078
        result[str(m)] = dict(**count, sha256=j.hexes(tags), errors=0)
        print("VERIFIED window", m, count, flush=True)
    return result


def pricing_front(n):
    eps = 1-n%2
    # Compute w by two parity products of D,Y then an order-17 solve.
    w = sum(17+t for t in ((n+1)//2, n//2) if t)
    h = 17 + tri(17)
    q = 0
    for i in (0,1):
        m = (35-eps-i)//2
        span = min((n+2-i)//2, m)
        q += min(span+m-1, span*m-span*(span-1)//2)
    return dict(odd_M=w, short_solve_M=h, parity_M=q, finish_M=n,
                M=w+h+q+n, I=1)


def model(n):
    cf = plan(n)
    shape = pricing_front(n)
    full_M = cf["M"]+shape["M"]
    full_I = cf["I"]+shape["I"]
    # Favour the comparator by charging the same optimized remainder
    # interpolation. Raw D'Y, quotient of length 34 and no second output row.
    direct = n+34+34+tri(34)+n
    seq = direct + cf["sequential_M"]
    return dict(inversion=cf, front=shape, each_M=full_M, each_I=full_I,
        both_T=2*(M_PRICE*full_M+I_PRICE*full_I),
        comparator_one_column_front_M=direct, comparator_each_M=seq,
        comparator_both_T=2*(M_PRICE*seq+I_PRICE*full_I))


def refined(terms, total, limit):
    """Bound the *additional* exception tariff even after paying for a full
    regular attempt on every case. Deterministic bound from measured counts."""
    assert all(c["back"]["g_ne_1_regular"] == 0 for c in terms.values())
    w = terms["weighted"]
    observed = [n for n, rows in enumerate(w["degree_hist"]) if rows]
    assert all(plan(n,True)["M"] == plan(n,False)["M"]+2 for n in observed)
    obs = [w[s] for s in ("forward","back")]
    m = sum(s["M"] for s in obs)
    i = sum(s["I"] for s in obs)
    f = sum(s["fallback"] for s in obs)
    steps = i-f
    # In a fallback of original degree n, one transition a_j -> b_(j-h)
    # costs (h+1)(n-h+2) when using the original coefficient loops.
    # Head solve + interpolate remainder and growing cofactor instead.
    for n in range(2,36):
        for h in range(1,n):
            old = (h+1)*(n-h+2)
            new = (h+1)+tri(h+1)+n+1
            assert 2*new <= old+6+14*(h-1)
    # At most 34 total degree drops before stopping. Keep the final scaling.
    upper = (m+6*steps+14*(34*f-steps)+35*f+1)//2
    back_fee = 2*M_PRICE + I_PRICE
    cap = (total+upper*M_PRICE+i*I_PRICE)/w["rows"]-back_fee
    return dict(calls=f, steps=steps, fallback_coefficient_M=m,
                fallback_interpolated_upper_M=upper, fallback_I=i,
                back_g_equals_one_fee_removed_T=back_fee,
                full_regular_T=model(35)["both_T"]-back_fee,
                weighted_mean_upper_T=cap, slack_at_this_tariff_T=limit-cap,
                scope="Only a projected arithmetic bound. g=1 for the reverse unweighted inverse. Attempt plus additional interpolation on every exceptional path.")


def budget(terms):
    room = j.rec7("budget")["PROJECTED"]["scenarios"]["connected"]["limits"]["285"]
    limit = room["after_separate_chart_floor"]
    sweep = {str(n):model(n) for n in range(1,36)}
    ref = terms["weighted"]
    total = sum(v*sweep[str(n)]["both_T"] for n,v in enumerate(ref["degree_hist"]) if n)
    extra = sum(ref[s]["M"]*M_PRICE+ref[s]["I"]*I_PRICE for s in ("forward","back"))
    weighted = (total+extra)/ref["rows"]
    ref35 = sweep["35"]
    win = {}
    for m, target in zip(j.WINDOWS, (14184,19368,24552)):
        p1, p2 = plan(m,False), plan(m+4,False)
        cm = p1["M"]+p2["M"]
        ci = p1["I"]+p2["I"]
        N = 2*m+8
        # Both solves use the reciprocal packet at the corresponding port.
        win[str(m)] = dict(inverse_only_M=cm, inverse_only_I=ci,
                           inverse_only_T=M_PRICE*cm+I_PRICE*ci, target_T=target,
                           plus_two_series_solves_T=M_PRICE*(cm+2*(N+tri(N)))+I_PRICE*ci)
    joined = direct_ledger(room,ref35["both_T"]//2)
    tight = refined(terms, total, limit)
    return dict(build=False, net_saving=None, Q=None, gate_T=None, HMR=None,
        direct_return=joined, refined=tight,
        phase=None, new_score=None, M_T=M_PRICE, I_T=I_PRICE,
        cap_after_separate_floors_T=limit, cap_before_separate_floors_T=room["missing_including_S3"],
        full_regular=ref35, excess_full_T=ref35["both_T"]-limit,
        full_regular_I_free_T=2*ref35["each_M"]*M_PRICE,
        weighted=dict(attempt_sum_T=total, extra_fallback_sum_T=extra,
                      mean_both_T=weighted, excess_T=weighted-limit),
        window_subtotals=win,
        assumptions=["Costed field products use interpolation, 42 T/M. Word checks use coefficients.",
                     "69 T per fresh inverse. No erasure fee. Public maps linear after fixing degree.",
                     "Each terminal direction includes one short reduction and one actual inversion.",
                     "Regular model assumes no zero Euclidean lead. Weighted mean pays an extra schoolbook fallback on exceptions only, without coherent routing.",
                     "One-column comparator simplifies the round 06 reference by stopping before its last division and dropping the extra output."],
        missing=["In-place D,K to moments overwrite or erasure of the locator and the scale",
                 "Simultaneous storage and cleanup of transfer polynomials and partial quotients",
                 "Coherent control, degree detection, padding selection and jumps",
                 "Gates, HMR, phase, global width, Chien interface and full charged total"])


def main():
    terms, rank = terminals()
    wins = windows()
    v = dict(scope="Words only, exact (FA,F*((FA)'B)^-1 mod A) and return. Independent D,K to 70 moments. Three separate controlled window tests.",
             direct_return_rank=rank,
             gate_T=None, Q=None, HMR=None, phase=None, errors=0,
             rows=sum(x["rows"] for x in terms.values()), terminal=terms, windows=wins,
             reference_sha256=j.digest(j.OLD6/"receipts"/"involution.json"),
             fixture_sha256=j.digest(j.OLD6/"tmp"/"tape.npy"))
    assert v["rows"] == 103078
    p = budget(terms)
    h = dict(track="max_exit",scope="Sparse derivative, two-ended continuant and one reciprocal shared as an algorithm with the windows",
             verified=dict(word_rows=v["rows"], errors=0, direct_moment_errors=0, rank=rank, gate_T=None, Q=None, HMR=None, phase=None,
                           window_active={m:c["active"] for m,c in wins.items()},
                           padded=sum(c["padded"] for c in terms.values()),
                           nonempty_nonlinear_pad=sum(c["nonempty_nonlinear_pad"] for c in terms.values()),
                           weighted_D_K_sha256=terms["weighted"]["sha256"]["D_K"]),
             projected=dict(regular_both_T=p["full_regular"]["both_T"],
                            weighted_both_T=p["weighted"]["mean_both_T"],
                            cap_T=p["cap_after_separate_floors_T"],
                            tighter_model=p["refined"], direct_to_moments=p["direct_return"],
                            build=False, net_saving=None),
             missing=p["missing"], build=False, net_saving=None)
    for name, obj in (("receipt.json",dict(VERIFIED=v,PROJECTED=p)), ("handoff.json",h)):
        dest = HERE/name
        text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
        if "--replay" in sys.argv:
            assert j.read(dest) == json.loads(text)
        else:
            dest.write_text(text, encoding="utf-8")
    print("PROJECTED", p["refined"], p["direct_return"], flush=True)
    print("VERIFIED rank", rank, flush=True)


if __name__ == "__main__":
    main()
