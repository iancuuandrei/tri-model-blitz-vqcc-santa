# SPDX-License-Identifier: Apache-2.0
r"""Fixed, public [4095,4025,71] RS benchmark. No circuit emission.

Apache-2.0, max_block. Uses the read-only #76 word replay by neon_bridge
and only the public additive basis from the #76 trace schedule. See REPORT.md.
Run in this directory only via python -I -B ..\guard.py check.py.
"""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
assert Path.cwd() == HERE
PATHS = {
    "replay": LAB / "free_width_arch_30/neon_bridge/check.py",
    "tape": LAB / "free_width_arch_06/tmp/tape.npy",
    "schedule": LAB / "source76/trace_plan.py",
    "permutation": LAB / "source76/best_v6_perm.json",
    "archive": LAB.parent / "dqi_astra76_grandfusion_q889/RESULTS.json",
}
PINS = {
    "replay": "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d",
    "tape": "70082bc1642a7616e25172628a15b395afe34f3e8c20c435c3ced7b657352799",
    "schedule": "3ea7125a9397ba31d8af2aca180c7b828547ed3aab8bfebbd182a2eb16aa6e01",
    "permutation": "d8564cac0b60a4eb63c257741cafe5091741e966dc61ca1482ff05206a1db1a0",
    "archive": "8923b75de704fbad77eb93d093a687442bdc1288bd493f06de1922a135ea1e87",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 19), b""):
            h.update(chunk)
    return h.hexdigest()


def library(k):
    spec = importlib.util.spec_from_file_location("block_" + k, PATHS[k])
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)  # Neither module runs its __main__.
    return lib


assert all(digest(v) == PINS[k] for k, v in PATHS.items())
P = library("replay")
T = library("schedule")
assert set(T.SCAN) == set(T.FULL[70:]) and len(T.SCAN) == 4026
BID = np.full(4096, -1, np.int32)
BID[list(T.FULL[70:])] = np.arange(70, 4096, dtype=np.int32) // 16
I = np.int32
mul, inv, sq = P.mul, P.INV, P.SQ
X = np.arange(4096, dtype=I)
GAIN = inv[mul(X, P.build_76_tables()["U_eval"])]
assert (GAIN[1:] != 0).all()
SPLITS = (1, 2, 3, 4, 6)


def power(a, n):
    y = np.ones_like(a)
    while n:
        if n & 1:
            y = mul(y, a)
        a = sq[a]
        n >>= 1
    return y


def anf(v, n=12):
    a = v.copy()
    for i in range(n):
        b = a.reshape(-1, 2, 1 << i)
        b[:, 1] ^= b[:, 0]
    return a


def rank(v):
    piv = {}
    for y in v:
        x = int(y)
        while x:
            k = x.bit_length()
            if k not in piv:
                piv[k] = x
                break
            x ^= piv[k]
    return len(piv)


def split_tables():
    data, proof = {}, {}
    pop = np.array([i.bit_count() for i in range(4096)])
    assert rank(anf(inv)[pop == 11]) == 12 and anf(inv)[4095] == 0
    for k in SPLITS:
        e, s = 4095 // (2**k - 1), 12 // k
        h, r = power(X, 4095 - e), power(X, e - 1)
        assert np.array_equal(power(h, 2**k), h)
        assert np.array_equal(mul(h, r), inv)
        deg_h, deg_r = 12 - s, s - 1
        for a, d, n in [(h, deg_h, k), (r, deg_r, 12)]:
            p = anf(a)
            assert not p[pop > d].any() and rank(p[pop == d]) == n
        orbit = {((e - 1) << j) % 4095 for j in range(12)}
        assert len(orbit) == 12
        # A(X)=D'(X)=sum a_j X^(2j). Frobenius positions k,2k,....
        positions = [t for t in range(12) if (e - 1) >> t & 1]
        assert positions == list(range(k, 12, k))
        exponents = {0}
        for t in positions:
            exponents = {a + (j << (t-k)) for a in exponents for j in range(18)}
        consecutive = next(i for i in range(max(exponents)+2) if i not in exponents)
        assert consecutive >= (64 if k < 6 else 18)
        values, enc = np.unique(h, return_inverse=True)
        assert len(values) == (1 if k == 1 else 2**k)
        data[k] = h, r, values, enc.astype(I)
        proof[str(k)] = dict(norm_exponent=e, weights=[4095-e, e-1],
            degrees_including_indicator=[12 + deg_h, deg_r], leading_ranks=[k, 12],
            residual_frobenius_orbit=len(orbit), residual_vandermonde_prefix=consecutive,
            slope_inputs=4096, bad_subfield=0, bad_products=0)
    # Dimension of the simultaneous slope functions (h_1 is constant).
    joint_rank = rank(sum(int(data[k][0][x]) << (12*i) for i, k in enumerate(SPLITS))
                      | (int(inv[x]) << 60) for x in range(4096))
    assert joint_rank == 12 + sum(SPLITS)
    proof["all_h_and_inv_rank_including_constant"] = joint_rank
    return data, proof


def selector_tables():
    """Only for validating every root, packed simple GF(2)-linear evaluation.
    For each of 4095*12 binary output forms, group the 432 coefficients by 8.
    """
    x = X[1:]
    y = np.ones_like(x)
    a = np.empty((len(x), 36, 12), dtype=np.uint16)
    for j in range(36):
        a[:, j, :] = mul(y[:, None], 1 << np.arange(12, dtype=I))
        y = mul(y, x)
    a = a.reshape(len(x), 432)
    table = np.empty((len(x), 12, 54), np.uint8)
    for k in range(12):
        table[:, k] = np.packbits((a >> k) & 1, bitorder="little", axis=1)
    return [[row.tobytes() for row in point] for point in table]


def find_roots(D, table):
    """Stream packed evaluations. No use of the tape's other 71 columns."""
    size = D.shape[1]
    planes = [int.from_bytes(np.packbits((c >> b) & 1, bitorder="little"), "little")
              for c in D for b in range(12)]
    tables = []
    for pos in range(0, len(planes), 8):
        tab = [0]
        for plane in planes[pos:pos+8]:
            tab += [i ^ plane for i in tab]
        tables.append(tab)
    allbits = (1 << size)-1
    found, points = [], []
    for x, rows in enumerate(table, 1):
        nz = 0
        for row in rows:
            z = 0
            for tab, mask in zip(tables, row):
                z ^= tab[mask]
            nz |= z
            if nz == allbits:
                break
        if nz != allbits:
            raw = (allbits ^ nz).to_bytes((size+7)//8, "little")
            lanes = np.flatnonzero(np.unpackbits(np.frombuffer(raw, np.uint8),
                                                  bitorder="little")).astype(I)
            found.append(lanes)
            points.append(np.full(len(lanes), x, I))
    if not found:
        return np.empty(0, I), np.empty(0, I)
    lanes, x = np.concatenate(found), np.concatenate(points)
    p = lanes.argsort(kind="stable")
    return lanes[p], x[p]


def histogram(counts, v):
    for k, n in zip(*np.unique(v, return_counts=True)):
        counts[str(int(k))] += int(n)


def degrees(D):
    return np.where(D.any(axis=0), len(D)-1-(D[::-1] != 0).argmax(axis=0), -1)


def zeros():
    return dict(rows=0, run=Counter(), flags=Counter(), D_degree=Counter(), N_degree=Counter(),
                failed_rows=[], counts=Counter(), weight=Counter(), cancelled_degree=Counter())


def check_batch(S, D, N, degree, table, a, probe, anchor, splits):
    n = len(S)
    c = a["counts"]
    c["valid"] += n
    c["D0_zero"] += int((D[0] == 0).sum())
    c["D0_N0_zero"] += int(((D[0] == 0) & (N[0] == 0)).sum())
    c["D0_Dprime0_zero"] += int(((D[0] == 0) & (D[1] == 0)).sum())
    lanes, x = find_roots(D, table)
    c["tested_nonzero_points"] += 4095*n
    c["root_incidents"] += len(x)
    dp = D[35, lanes]
    x2 = sq[x]
    for j in range(33, 0, -2):
        dp = mul(dp, x2) ^ D[j, lanes]
    nv = N[34, lanes]
    for j in range(33, -1, -1):
        nv = mul(nv, x) ^ N[j, lanes]
    weight = mul(nv, inv[dp])
    e = mul(weight, GAIN[x])
    c["root_Dprime_zero"] += int((dp == 0).sum())
    c["root_N_zero"] += int((nv == 0).sum())
    c["root_N_nonzero_Dprime_zero"] += int(((nv != 0) & (dp == 0)).sum())
    c["root_N_zero_Dprime_nonzero"] += int(((nv == 0) & (dp != 0)).sum())
    c["true_in_SCAN"] += int(((e != 0) & (BID[x] != -1)).sum())
    c["true_incidents"] += int((e != 0).sum())
    for k, (h, r, _, _) in splits.items():
        b = mul(mul(GAIN[x], nv), mul(h[dp], r[dp]))
        c["split_field_errors_k" + str(k)] += int((e != b).sum())
    starts = np.flatnonzero(np.r_[True, lanes[:-1] != lanes[1:]]) if len(lanes) else np.empty(0, I)
    active = lanes[starts]
    def collect(v):
        out = np.zeros(n, I)
        if len(active):
            out[active] = np.bitwise_xor.reduceat(v, starts)
        return out
    w = np.bincount(lanes[e != 0], minlength=n)
    assert (w <= 35).all()
    histogram(a["weight"], w)
    histogram(a["cancelled_degree"], degree - w)
    # Exact check in the original moment orientation: k=1..70.
    bad = np.zeros(n, bool)
    term = e
    for j in range(70):
        term = mul(term, x)
        bad |= (collect(term) != S[:, j])
    c["bad_moment_rows"] += int(bad.sum())
    # Polynomial identity N = sum weight_x * D/(X+x), via synthetic division.
    quotient = np.zeros(len(x), I)
    residual = np.zeros(n, bool)
    for j in range(34, -1, -1):
        quotient = mul(quotient, x) ^ D[j+1, lanes]
        residual |= (collect(mul(quotient, weight)) != N[j])
    c["wrong_root_values"] += int((mul(quotient, x) != D[0, lanes]).sum())
    c["bad_partial_fraction_rows"] += int(residual.sum())
    if probe is not None:
        use = (BID[x] >= 0) & (e != 0) & ~bad[lanes] & ~residual[lanes]
        add_pairs(probe, anchor[lanes[use]], x[use], dp[use], splits)


def add_pairs(probe, rows, x, dp, splits):
    """Only empirical witnesses. These labels never enter a proposed control."""
    for k, rep in probe["rep"].items():
        np.minimum.at(rep, (x, splits[k][3][dp]), rows)
    # Group by actual lane, then aligned affine V4 block, then site.
    g = (rows.astype(np.int64) << 8) | BID[x]
    p = np.argsort((g << 12) | x)
    rows, g, x, dp = rows[p], g[p], x[p], dp[p]
    for d in range(1, 16):
        i = np.flatnonzero(g[d:] == g[:-d])
        if len(i) == 0:
            break
        probe["pairs"].append(np.stack([x[i], x[i+d], dp[i], dp[i+d], rows[i]]))


def replay(splits):
    table = selector_tables()
    data = np.load(PATHS["tape"], mmap_mode="r", allow_pickle=False)
    assert data.shape == (103078, 141) and data.dtype == np.uint16
    probe = dict(pairs=[], rep={k: np.full((4096, 2**k), 102400, I)
                                for k in SPLITS if k > 1})
    by_cohort = {}
    for name, lo, hi in (("weighted", 0, 102400), ("historical", 102400, 102414),
                         ("directed", 102414, 103078)):
        a, sd, ss = zeros(), hashlib.sha256(), hashlib.sha256()
        a["rows"] = hi - lo
        for base in range(lo, hi, 24576):
            end = min(hi, base+24576)
            S = np.ascontiguousarray(data[base:end, :70])
            ss.update(S.astype("<u2", copy=False).tobytes())
            D, N = np.empty((36, len(S)), np.uint16), np.empty((35, len(S)), np.uint16)
            good = np.zeros(len(S), bool)
            for j in range(0, len(S), 2048):
                idx = slice(j, j+2048)
                reason, d, n, _, stats = P.run_76_batch(
                    np.ascontiguousarray(S[idx].T, dtype=I), first_test=17)
                D[:, idx], N[:, idx] = d, n
                a["flags"].update(stats)
                a["run"].update(r or "ok" for r in reason)
                good[idx] = [not r for r in reason]
                a["failed_rows"].extend([base+j+i, r, int(i_d), int(i_n)]
                    for i, (r, i_d, i_n) in enumerate(zip(reason, degrees(d), degrees(n))) if r)
            sd.update(np.vstack((D, N)).T.astype("<u2", copy=False).tobytes())
            deg = degrees(D)
            histogram(a["D_degree"], deg)
            histogram(a["N_degree"], degrees(N))
            assert (deg[good] == 35).all()
            if good.any():
                check_batch(S[good], D[:, good], N[:, good], deg[good], table, a,
                            probe if name == "weighted" else None,
                            np.arange(base, end, dtype=I)[good], splits)
            print("REPLAY", name, end, dict(a["run"]), flush=True)
        a["moments_row_u16le"] = ss.hexdigest()
        a["DN_row_u16le"] = sd.hexdigest()
        by_cohort[name] = a
        print("CHECK", name, dict(a["counts"]), flush=True)
    return by_cohort, probe


def joint_witnesses(probe, splits):
    x, y, a, b, row = np.hstack(probe["pairs"])
    assert ((x < y) & (BID[x] == BID[y]) & (a != 0) & (b != 0)).all()
    pid, pidx = np.unique((x << 12) | y, return_inverse=True)
    pidx = pidx.astype(np.int64)
    xs, ys = pid >> 12, pid & 4095
    n = np.bincount(BID[BID >= 0])
    out = dict(affine_dimension=4, public_basis=list(T.BASIS[:4]),
               public_cosets=int(np.count_nonzero(n)), unordered_active_pairs=int((n*(n-1)//2).sum()),
               observed_pairs=len(pid), joint_root_incidents=len(row),
               single_row_indexing="zero-based in tape, weighted cohort only",
               by_k={})
    for k, rep in probe["rep"].items():
        h, _, values, enc = splits[k]
        jx, jy = h[a], h[b]
        u, v = enc[a], enc[b]
        def counts(key, bits):
            return np.bincount(np.unique((pidx << bits) | key) >> bits, minlength=len(pid))
        joint = counts((u << k) | v, 2*k)
        hx = counts(u, k)
        hy = counts(v, k)
        ratios = counts(mul(jx, inv[jy]), 12)
        singles = (rep != 102400).sum(axis=1)
        lx = singles[xs] + joint - hx
        ly = singles[ys] + joint - hy
        lower = np.maximum(lx, ly)
        win = int(lower.argmax())
        swap = ly[win] > lx[win]
        x0, y0 = (int(ys[win]), int(xs[win])) if swap else (int(xs[win]), int(ys[win]))
        loc = np.flatnonzero(pidx == win)
        vals0, vals1 = (jy, jx) if swap else (jx, jy)
        co = sorted([int(row[i]), int(vals0[i]), int(vals1[i])] for i in loc)
        single = [[int(values[j]), int(r)] for j, r in enumerate(rep[x0]) if r < 102400]
        need = len(single) + len({(i, j) for _, i, j in co}) - len({i for _, i, j in co})
        assert need == lower[win]
        witness = dict(x=x0, y=y0, coset=int(BID[x0]), states_needed=need,
                       states_offered=2**k, x_value_and_first_row=single,
                       joint_row_hx_hy=co)
        out["by_k"][str(k)] = dict(
            pairs_violating_public_rescaling=int((ratios > 1).sum()),
            pairs_violating_arbitrary_decoding=int((lower > 2**k).sum()),
            cosets_violating_arbitrary_decoding=len(np.unique(BID[xs[lower > 2**k]])),
            worst_witness=witness)
        print("WITNESS", k, x0, y0, need, "versus", 2**k, flush=True)
    return out


def qrank(M):
    a = M.copy()
    p = 0
    for j in range(a.shape[1]):
        active = np.flatnonzero(a[p:, j])
        if not len(active):
            continue
        i = p + active[0]
        a[[p, i]] = a[[i, p]]
        a[p] = mul(a[p], inv[a[p, j]])
        a[p+1:] ^= mul(a[p+1:, j:j+1], a[p])
        p += 1
    return p


def check_jets():
    out = {}
    for b in (2, 4, 8, 16, 18, 19, 22, 32, 35, 36, 64):
        xs = np.asarray(T.FULL[70:70+b], dtype=I)
        d = np.ones((b, 36), dtype=I)
        for j in range(1, 36):
            d[:, j] = mul(d[:, j-1], xs)
        a = np.zeros_like(d)
        a[:, 1::2] = d[:, :35:2]
        r = [qrank(np.vstack((d, a))), qrank(d[:, :35]), qrank(a)]
        assert r == [min(2*b, 36), min(b, 35), min(b, 18)]
        out[str(b)] = r
    return out


def mixed_test():
    """Exhaust all sums of <=2 simple alternating 3-forms on F2^6.
    First three axes = N, last three = auxiliary. Test only the symbolic lemma.
    """
    from itertools import combinations
    triples = list(combinations(range(6), 3))
    # Each nonzero decomposable trivector occurs once for each ordered basis.
    forms = set()
    for a, b, c in combinations(range(1, 64), 3):
        if a ^ b == c:
            continue
        cols = [((a >> i) & 1) | ((b >> i & 1) << 1) | ((c >> i & 1) << 2)
                for i in range(6)]
        mask = 0
        for bit, (i, j, l) in enumerate(triples):
            x, y, z = cols[i], cols[j], cols[l]
            if x and y and x != y and z not in (0, x, y, x ^ y):
                mask |= 1 << bit
        forms.add(mask)
    assert len(forms) == 1395 and 0 not in forms
    forbidden = sum(1 << i for i, t in enumerate(triples) if t[1] < 3)
    indices = [[triples.index((i, j, k)) for j, k in combinations(range(3, 6), 2)]
               for i in range(3)]
    def read_rank(f):
        return rank(sum(((f >> j) & 1) << k for k, j in enumerate(row)) for row in indices)
    one, two, mixed = Counter(), Counter(), Counter()
    for f in forms:
        if not (f & forbidden):
            one[str(read_rank(f))] += 1
    for f, g in combinations(sorted(forms), 2):
        v = f ^ g
        if not (v & forbidden):
            r = read_rank(v)
            two[str(r)] += 1
            if f & forbidden:
                mixed[str(r)] += 1
    assert max(map(int, one)) == 1 and max(map(int, two)) == 2 and mixed["2"]
    return dict(axes=[3, 3], decomposable=len(forms),
                pairs=len(forms)*(len(forms)-1)//2, admissible_single_ranks=dict(one),
                admissible_pair_ranks=dict(two), cancellation_pair_ranks=dict(mixed))


def projection():
    # Conditional score comparison from the exact archived whole-circuit mean;
    # the #76 stage allocation is the archive's replay, not an official split.
    result = json.loads(PATHS["archive"].read_text(encoding="utf-8-sig"))
    assert result["Q"] == 889 and result["build"] == 76
    f = result["official"]
    t76 = f["mean_T"]
    block76 = sum(f["stage_means"][k] for k in ("converter", "chien", "converter_return"))
    rest = t76 - block76
    scale = f["mean_score"]/t76/889**2/1e9
    nbar = 4026 * 4095 / 4096
    def need(b, k):
        return 865 + k*b + (12*max(0, b-18) if k < 6 else 0)
    def mixed_need(b):
        # s points use k<6. Their residuals have distinct degree by k, all >1.
        # The remaining b-s residuals have rank 12*min(18,b-s).
        widths = [865+s+6*(b-s)+12*max(0, s+min(b-s,18)-18) for s in range(b+1)]
        assert min(widths) == min(need(b, k) for k in SPLITS)
        return min(widths)
    # Independent banks, arbitrary mixture of public point sets and k.
    # A single large bank lower-bounds the fixed width for every shot.
    rows = []
    for b in range(1, 64):
        k = min(SPLITS, key=lambda a: need(b, a))
        q = max(889, mixed_need(b))
        rate = (21*min(b, 18) + 12*min(b, 35)) / b
        score = (rest + nbar*rate)*q*q*scale
        cap = (300/(scale*q*q)-rest)/rate
        rows.append(dict(size=b, k_min_width=k, Q_floor=q, block_T_per_site=rate,
                         lower_B_uniform_marginals=score, active_cap_for_300_B=cap))
    q64 = mixed_need(64)
    assert q64*q64*scale*rest > 300
    assert max(r["size"] for r in rows if r["Q_floor"] == 889) == 18
    assert min(r["lower_B_uniform_marginals"] for r in rows) > 300
    assert max(r["active_cap_for_300_B"] for r in rows) < 4026
    generic = []
    for b in range(1, 19):
        # ell = number of independent linear output combinations already readable.
        def rate_at(ell):
            return (33*b-ell+(ell+11)//12)/b
        cap = min(12*b, 24)
        score_first = min((rest+nbar*rate_at(e))*max(889,865+e)**2*scale for e in range(12*b+1))
        if b >= 6:
            assert rate_at(cap) > 29
        if b >= 14:
            assert score_first > 300
        generic.append(dict(size=b, ell_max_at_Q889=cap, T_per_site_floor_Q889=rate_at(cap),
                            lower_B_uniform_all_widths=score_first))
    print("BOUND", min(r["lower_B_uniform_marginals"] for r in rows),
          max(r["active_cap_for_300_B"] for r in rows), flush=True)
    return dict(
        build=False, net_saving=None, full_T=None, full_Q=None, candidate_score_B=None,
        scope="Separate simultaneous (w,r) banks, all D,N, affine Clifford/CCZ readout. No interbank nonlinear reuse.",
        conditions="Fixed #76 outside charge, penalty and Q>=889. 4026 sites after opening. Uniform marginal residual mask is conditional.",
        outside_T=rest, archived_block_T=block76, expected_active_uniform=nbar,
        lower_T_dense_Q889=4026*33, lower_T_uniform_Q889=nbar*33,
        lower_B_uniform_all_widths=min(min(r["lower_B_uniform_marginals"] for r in rows), q64*q64*scale*rest),
        active_cap_for_300_B_all_widths=max(r["active_cap_for_300_B"] for r in rows),
        Q_if_64_or_more=q64, outside_only_floor_B_if_64_or_more=q64*q64*scale*rest,
        arbitrary_D_features=[r for r in generic if r["size"] in (4,6,8,12,14,16,18)],
        examples=[r for r in rows if r["size"] in (16,18,19,20,22,23,32,35,36,48,63)],
        excluded="Any physical-domain relaxation, nonlinear carry between banks, fused N-dependent work, or other readout requires a new analysis.")


def main():
    splits, proof = split_tables()
    verified = dict(script_sha256=digest(Path(__file__)), inputs=PINS, normalizations=proof,
                    mixed_cubic=mixed_test(), sample_ranks_Djet_N_Dprime=check_jets(),
                    algebraic_bounds=dict(domain="Arbitrary coefficients D[36], N[35], inv(0)=0",
                        normalized_1_to_18_T_floor_per_active=33, preparation_per_site=21,
                        mixed_CCZ_per_site=12, full_rank_at_degree_11=12,
                        normalized_mixed_width_floor="865 + min(b + 12*(b-18)_+, 6*b), b capped at 64",
                        arbitrary_D_features="1<=b<=18, ell=dim(C intersect affine readout features), T>=33*b-ell+ceil(ell/12), Q>=865+ell"))
    projected = projection()
    by_cohort, pairs = replay(splits)
    verified["cohorts"] = by_cohort
    verified["witnesses"] = joint_witnesses(pairs, splits)
    handoff = dict(track="max_block", build=False, net_saving=None, scope=projected["scope"],
        verified=dict(bounds=verified["algebraic_bounds"],
            run={k: v["run"] for k, v in by_cohort.items()},
            counts={k: v["counts"] for k, v in by_cohort.items()},
            witnesses={k: {p: v["worst_witness"][p] for p in ("x", "y", "states_needed", "states_offered")}
                       for k, v in verified["witnesses"]["by_k"].items()}),
        projected={k: v for k, v in projected.items() if k != "examples"},
        missing=["No gate candidate, cleanup or HMR simulation.", "No lower bound for all physical #76 circuits."],
        script_sha256=verified["script_sha256"])
    for filename, obj in (("receipt.json", dict(VERIFIED=verified, PROJECTED=projected)),
                          ("handoff.json", handoff)):
        path = HERE / filename
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True,
                                   allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        assert json.loads(path.read_text(encoding="utf-8")) == obj
        print(filename, digest(path), flush=True)


if __name__ == "__main__":
    main()
