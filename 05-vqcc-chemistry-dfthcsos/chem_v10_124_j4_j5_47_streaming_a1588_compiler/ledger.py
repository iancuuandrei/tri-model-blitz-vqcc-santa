# SPDX-License-Identifier: Apache-2.0
"""Reconcile every retained circuit against its audit, then price the verified menu."""

from stream47 import *
from atlas import grid, case
from verify47 import chunks
from fractions import Fraction
from types import SimpleNamespace
from collections import Counter
import math
import guard

SHAPES = [(24, 63, 24), (24, 63, 22), (24, 63, 20), (26, 63, 20), (15, 95, 29)]
TARGETS = [220, 210, 200]
RATES = ["46.95", "46.94", "47", "46.95825279715382", "46.946760070658414", "46.936009491131315"]


def independent_profile(delta):
    """Audit the original legal rows using packed output masks, without the planner."""
    a, j = delta.shape
    lane = delta.astype("u8") @ (np.uint64(1) << np.arange(0, 7 * j, 7, dtype="u8"))
    i = np.arange(a)
    mixed = lane ^ lane[i % 16] ^ lane[i - i % 16] ^ lane[0]
    rank = len(d._span(mixed.tolist()))
    raw = np.pad(lane, (0, (-a) % 16)).reshape(-1, 16)
    for d0 in (1, 2, 4, 8):
        for k in range(16):
            if k & d0:
                raw[:, k] ^= raw[:, k ^ d0]
    if a % 16:
        raw[-1, a % 16 :] = 0
    active = {k for k in range(1, 16) if raw[:, k].any()}
    return rank, min(L for L in MASKS if active <= set(MASKS[L]))


def receipts(complete=True):
    items = {}
    for root in ["cases", "refined", "families", "controls"]:
        for path in sorted((ROOT / root).glob("*/audit.json")):
            f = path.parent
            z = load(path)
            a, j = z["A"], z["J"]
            assert z["official"] == "dfthcsos.scoreinfra.circuits.recover_words_from_circuits"
            assert (
                z["shots_per_circuit_per_direction"] == a * 64 and z["repeats_each_direction"] == 64
            )
            assert not any(
                z[t]
                for t in (
                    "z_pow",
                    "phase_errors",
                    "scratch_errors",
                    "word_errors",
                    "selection_errors",
                )
            )
            assert z["peak_rss"] < 300000000
            assert sum(b["repeats"] for b in z["recovery"]) == 64
            assert len({b["seed"] for b in z["recovery"]}) == len(z["recovery"])
            assert all(
                b["recovered_u8_sha256"] == z["words_sha256"]
                and str(official.initial_seed(z["digest_kmb"], b["salt"])) == b["seed"]
                and round(b["both"] * b["repeats"] * a) == b["executed"]
                for b in z["recovery"]
            )
            assert (
                abs(
                    sum(b["executed"] for b in z["recovery"]) / (128 * a)
                    - z["observed_mean_one_way"]
                )
                < 1e-8
            )
            if (f / "pair.npz").is_file():
                with np.load(f / "pair.npz", allow_pickle=False) as p:
                    x = p["prev"]
                    y = p["nxt"]
                    assert (
                        sha(x.tobytes()) == z["identity"]["prev_sha256"]
                        and sha(y.tobytes()) == z["identity"]["nxt_sha256"]
                    )
                    words = x ^ y
                if "source" in z["identity"]:
                    assert (
                        sha(safe(z["identity"]["source"]).read_bytes()) == z["identity"]["sha256"]
                    )
            else:
                words = np.load(f / "words.npy", allow_pickle=False)
            assert sha(words.tobytes()) == z["words_sha256"] and words.shape == (a, z["angles"])
            assert (
                len(z["records"])
                == math.ceil(z["angles"] / j)
                == len(list(f.glob("angle_k_*.kmb")))
            )
            digest = hashlib.sha256()
            for k, x, y in chunks(words, j):
                r = z["records"][k]
                p = f / f"angle_k_{k}.kmb"
                assert p == ROOT / r["path"]
                raw = p.read_bytes()
                digest.update(raw)
                assert sha(raw) == r["sha256"] and r["delta_sha256"] == sha((x ^ y).tobytes())
                assert (
                    r["mode"] == z["mode"]
                    and r["qubits"] <= 128
                    and len(r["mutations_rejected"]) >= 9
                )
                assert r["ccx"] + r["ccz_if"] / 2 == r["expected"] == r["plan"]["expected"]
                if "components" in r["plan"]:
                    assert sum(r["plan"]["components"].values()) == r["ccx"]
                observed_profile = independent_profile(x ^ y)
                assert observed_profile == (r["plan"]["rank"], r["plan"]["L"])
            assert digest.hexdigest() == z["digest_kmb"]
            assert sum(t["expected"] for t in z["records"]) == z["expected_one_way"]
            if not any(t["ccz_if"] for t in z["records"]):
                assert z["expected_one_way"] == z["observed_mean_one_way"]
            tag = f.relative_to(ROOT).as_posix()
            items[tag] = z | dict(receipt_sha256=sha(path.read_bytes()))
    if complete:
        assert set((ROOT / r["path"]) for z in items.values() for r in z["records"]) == set(
            p
            for folder in ("cases", "refined", "controls", "families")
            for p in (ROOT / folder).rglob("*.kmb")
        )
    return items


def matrix(items, partial=False):
    rows = []
    for a, j, r, L in grid():
        row = dict(A=a, J=j, rank=r, L=L)
        for mode in ("strict", "sign"):
            key = f"A{a}_J{j}_r{r}_L{L}_{mode}"
            options = [path for path in ("cases/" + key, "refined/" + key) if path in items]
            if partial and not options:
                break
            winner = min(options, key=lambda k: items[k]["expected_one_way"])
            z = items[winner]
            rec = z["records"][0]
            assert (
                z["mode"] == mode
                and z["A"] == a
                and z["J"] == j
                and rec["plan"]["rank"] == r
                and rec["plan"]["L"] == L
            )
            assert all(items[x]["words_sha256"] == z["words_sha256"] for x in options)
            if mode == "sign":
                assert z["words_sha256"] == row["delta_sha256"]
            row.update(source=z["identity"]["kind"], delta_sha256=z["words_sha256"])
            row[mode] = dict(
                cost=z["expected_one_way"],
                observed=z["observed_mean_one_way"],
                file=winner,
                variants=options,
                plan=rec["plan"]["plan"],
                components=rec["plan"]["components"],
                qubits=rec["qubits"],
            )
        else:
            rows.append(row)
    return rows


def resources(shape, j):
    from dfthcsos.verify import resource_costs

    a = 76 + shape[0] * shape[1]
    m = SpinFreeData_V1(*shape, 76, 10, 7)
    o = m.outer_state_prep_qubit_cost()
    i = m.inner_state_prep_qubit_cost()
    q = (
        o["persistent"]
        + i["persistent"]
        + j * 7
        + max(o["temporary"], i["temporary"], 128 - 11 - j * 7)
    )
    fixed = m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations()
    folder = ROOT / "families" / f"J{j}"
    cs = official.load_circuits(folder)
    t = 2 * load(folder / "audit.json")["observed_mean_one_way"]
    check = resource_costs(
        SimpleNamespace(num_orbitals=76, w=SimpleNamespace(shape=shape)), cs, 7, t
    )
    assert q == check["qubits"] and fixed == check["heuristic_toffoli"] and q <= 420
    assert check["toffoli"] == fixed + t and check["angles_within_cap"] and check["keep_bits"] == 10
    return dict(
        shape="/".join(map(str, shape)),
        A=a,
        J=j,
        N=math.ceil(75 / j),
        Q=int(q),
        T_nl=int(fixed),
        outer_T=int(m.outer_state_prep()),
        inner_T=int(m.inner_state_prep()),
        givens_T=int(m.givens_rotations()),
        outer_Q=o,
        inner_Q=i,
        resource_costs_crosscheck=dict(T_nl=check["heuristic_toffoli"], Q=check["qubits"]),
    )


def limits(s, rate):
    # Integer unit = twice the expected pass cost. Strict inequality uses ceiling - 1.
    scale = Fraction(rate) * s["Q"]
    out = {}
    for target in TARGETS:
        v = Fraction(target * 10**6, 1) / scale - s["T_nl"]
        out[str(target)] = dict(
            strict_pass=(math.ceil(v) - 1) / 2,
            inclusive_pass=math.floor(v) / 2,
            strict_integer_pass=math.ceil(v / 2) - 1,
            inclusive_integer_pass=math.floor(v / 2),
        )
    return out


def score(s, cost, rate="46.95"):
    return float(Fraction(rate) * s["Q"] * (s["T_nl"] + int(2 * cost)))


def profile(s, rows, mode, rate="46.95", detail=True):
    points = {
        (v["rank"], v["L"]): v[mode]["cost"] for v in rows if v["A"] == s["A"] and v["J"] == s["J"]
    }
    lead = points.pop((6 * s["J"], 15))
    n = s["N"]
    choices = {k: v for k, v in points.items() if v < lead}
    cap = limits(s, rate)
    options = []

    def planrow(k, price, f):
        p = lead * (n - f) + price * f
        return dict(
            leaders=n - f,
            followers=f,
            r=k[0],
            L=k[1],
            pass_cost=p,
            projected_score=score(s, p, rate),
        )

    for k, price in points.items():
        opts = [planrow(k, price, f) for f in range(n)]
        limits_by_target = {}
        for t, b in cap.items():
            first = next((x for x in opts if x["pass_cost"] <= b["strict_pass"]), None)
            inc = next((x for x in opts if x["pass_cost"] <= b["inclusive_pass"]), None)
            limits_by_target[t] = dict(
                strict_min_followers=first["followers"] if first else None,
                inclusive_min_followers=inc["followers"] if inc else None,
                first_strict=first,
            )
        options.append(
            dict(
                r=k[0],
                L=k[1],
                price=price,
                targets=limits_by_target,
                one_leader=opts[-1],
                zero_leaders_conditional=planrow(k, price, n),
            )
        )

    def ordering(x):
        return x["followers"], -x["r"] * x["L"], -x["r"], x["pass_cost"]

    best = {}
    for t, b in cap.items():
        eligible = [
            v["targets"][t]["first_strict"] for v in options if v["targets"][t]["first_strict"]
        ]
        best[t] = min(eligible, key=ordering) if eligible else None
    cheapest = min((x["one_leader"] for x in options), key=lambda x: x["pass_cost"])
    z = dict(
        shape=s["shape"],
        mode=mode,
        J=s["J"],
        lambda_eff=rate,
        leader=lead,
        limits=cap,
        all_dense_projected=score(s, n * lead, rate),
        min_followers=best,
        cheapest_one_leader=cheapest,
    )
    z["unrestricted_min_followers"] = {}
    for t, b in cap.items():
        feasible = [
            p["zero_leaders_conditional"]
            for p in options
            if p["zero_leaders_conditional"]["pass_cost"] <= b["strict_pass"]
        ]
        z["unrestricted_min_followers"][t] = best[t] or (
            min(feasible, key=ordering) if feasible else None
        )
    z["cheapest_unrestricted"] = min(
        (v["zero_leaders_conditional"] for v in options), key=lambda p: p["pass_cost"]
    )
    if detail:
        z["by_profile"] = options
        z["mixed_frontier"] = mixed(s, choices, lead, cap, rate)
    return z


def mixed(s, choices, lead, cap, rate):
    # At every follower count keep the exact nondominated frontier in cost and sum rL.
    n = s["N"]
    front = {0: (0, ())}
    result = {}
    for f in range(n):
        for t, b in cap.items():
            viable = [
                (size, -p, seq)
                for p, (size, seq) in front.items()
                if (n - f) * lead + p <= b["strict_pass"]
            ]
            if viable and t not in result:
                size, neg, seq = max(viable)
                cost = (n - f) * lead - neg
                result[t] = dict(
                    leaders=n - f,
                    followers=f,
                    by_type=dict(Counter("r%d_L%d" % k for k in seq)),
                    sum_rL=size,
                    pass_cost=cost,
                    projected_score=score(s, cost, rate),
                )
        if f == n - 1:
            break
        pool = {}
        for p, (v, seq) in front.items():
            for k, c in choices.items():
                opt = (v + k[0] * k[1], seq + (k,))
                if p + c not in pool or opt > pool[p + c]:
                    pool[p + c] = opt
        front = {}
        top = -1
        for p in sorted(pool):
            if pool[p][0] > top:
                front[p] = pool[p]
                top = pool[p][0]
    return {t: result.get(t) for t in cap}


def assemble():
    items = receipts()
    rows = matrix(items)
    shapes = [resources(s, j) for s in SHAPES for j in (5, 4)]
    families = []
    for tag in ("families/J5", "families/J4"):
        z = items[tag]
        for s in shapes:
            if z["A"] != s["A"] or z["J"] != s["J"]:
                continue
            p = z["observed_mean_one_way"]
            families.append(
                dict(
                    name=tag,
                    shape=s["shape"],
                    Q=s["Q"],
                    T_nl=s["T_nl"],
                    J=z["J"],
                    pass_cost=p,
                    projected=score(s, p),
                    lambda_for_equality_200M=2e8 / (s["Q"] * (s["T_nl"] + 2 * p)),
                    headroom_to_strict_pass=limits(s, "46.95")["200"]["strict_integer_pass"] - p,
                )
            )
    byrate = {
        r: [profile(s, rows, mode, r, r == RATES[0]) for s in shapes for mode in ("strict", "sign")]
        for r in RATES
    }
    peak_by_job = {
        name: max(
            (z["peak_rss"] for tag, z in items.items() if tag.startswith(name + "/")), default=0
        )
        for name in ("cases", "families", "refined", "controls")
    }
    files = {
        p.name: sha(p.read_bytes())
        for p in [*ROOT.glob("*.py"), *ROOT.glob("*.cpp"), *ROOT.glob("*.dll")]
    }
    import dfthcsos.verify as verify
    from dfthcsos.scoreinfra import costs_prepare

    external = {
        str(p): sha(p.read_bytes())
        for p in [Path(m.__file__) for m in (official, verify, costs_prepare, km)] + [d.solver]
    }
    verify_stats = dict(
        circuits=sum(len(z["records"]) for z in items.values()),
        receipts=len(items),
        official_calls=sum(len(z["recovery"]) for z in items.values()),
        shots_each_direction=sum(z["A"] * 64 * len(z["records"]) for z in items.values()),
        mutation_rejections=sum(
            len(r["mutations_rejected"]) for z in items.values() for r in z["records"]
        ),
        max_qubits=max(r["qubits"] for z in items.values() for r in z["records"]),
        nonzero_z_pow=0,
        phase_errors=0,
        word_errors=0,
        scratch_errors=0,
        selection_errors=0,
        peak_by_group=peak_by_job,
        compiler_builds=[load(ROOT / p) for p in ("build.json", "globalbuild.json")],
        aggregation_peak=peak(),
        sim_peak=max(peak_by_job.values()),
        peak_private_job_commit=max(z["peak_commit"] for z in items.values()),
    )
    hybrids = []
    for s in shapes:
        if s["A"] not in (1588, 1501) or s["J"] != 5:
            continue
        mode = "sign" if s["A"] == 1588 else "strict"
        tag = "controls/borrow1588" if s["A"] == 1588 else "controls/bridge1501"
        other = items[tag]["expected_one_way"]
        new = [
            v | {mode: dict(cost=other)}
            if (v["A"], v["J"], v["rank"], v["L"]) == (s["A"], 5, 30, 15)
            else v
            for v in rows
        ]
        hybrids.append(profile(s, new, mode) | dict(control=tag))
    return dict(
        version="V10-124",
        license="Apache-2.0",
        scope="VERIFIED emitted circuit costs. PROJECTED scores. No new chemistry evaluation.",
        planning_lambda=RATES[0],
        masks=MASKS,
        stats=verify_stats,
        sanity=load(ROOT / "sanity.json"),
        resources=shapes,
        full_synthetic_families=families,
        matrix=rows,
        blueprints=byrate,
        hybrid_blueprints=hybrids,
        receipts=items,
        local_sha256=files,
        external_sha256=external,
    )


if __name__ == "__main__":
    data = assemble()
    save(ROOT / "results.json", data)
    print(data["stats"], peak())
