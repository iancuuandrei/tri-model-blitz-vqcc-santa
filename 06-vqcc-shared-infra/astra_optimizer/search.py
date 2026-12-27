"""Finite Pareto search. Exact structural counts, then numerical rejection."""
from dataclasses import asdict, replace
from itertools import product
from math import gcd
import numpy as np
from invsqrt import Plan, fixed, lookup_info

V1 = "v1_minimax_horner_gidney"
V2 = "v2_selectswap_pareto"
V3 = "v3_pebble_uncompute"


def predict(spec, p):
    """Count the precise windows implemented by arithmetic.py without a tape."""
    _, sizes = lookup_info(spec, p)
    w, n, k = spec.width, spec.n_p, p.k
    if p.newton:
        raise ValueError("use actual Bennett counts")
    shifts = [1 << j for j in range(n.bit_length())] if p.compact else [1]*n
    flags = n.bit_length() if p.compact else 2*n-1
    norm = w + flags
    peak = norm + (2*n-1 if p.compact else 0)
    cost = (2*n-1)*(2 if p.compact else 1)
    cost += 2*sum(w-gcd(w, 2*s) for s in shifts)
    h = k - (p.lam.bit_length()-1)
    loader = (3*(1 << (h-2))-1 if h >= 2 else 0) + (p.lam-1)*sum(sizes)
    cost += loader
    live = norm + p.lam*sum(sizes)
    peak = max(peak, live+h-1)
    if p.measure:
        decoders = (1 << (k//2)) + (1 << (k-k//2))
        cost += decoders-2
        peak = max(peak, norm+decoders)
    else:
        cost += loader
    f = w-k
    guard = min(f, p.guard)
    for i in reversed(range(1, p.degree+1)):
        a = sizes[i]
        rows = [a-max(0, f-guard-j) for j in range(f)]
        rows = [r for r in rows if r > 0]
        # First row AND is erased directly. Other rows contain a ripple
        # and a temporary AND row, both reconstructed on the inverse pass.
        mul = 0 if not rows else rows[0]+4*sum(rows[1:])
        keep = not (p.eager and i > 1)
        cost += mul*(1 if keep else 2) + 2*(sizes[i-1]-1)
        live += a+guard
        peak = max(peak, live+2*max(rows[1:], default=0), live+sizes[i-1]-1)
        if not keep:
            live -= a+guard
    b = p.b+n
    cost += 2*sum(b+1-gcd(b+1, s) for s in shifts)
    peak = max(peak, live+n)
    q = max(peak, live+n+b-2)+b
    return dict(Q_peak=q, N_Toffoli=cost+b-2, N_T=0,
                C_fusion=q*(cost+b-2), native_Q=peak, native_Toffoli=cost)


def samples(spec, count=65536):
    rng = np.random.default_rng(20261225)
    edge = [i+j for power in range(spec.width) for i in [1 << power]
            for j in (-2, -1, 0, 1, 2) if 1 <= i+j <= spec.maximum]
    return np.unique(np.concatenate([np.arange(1, min(1024, spec.maximum)+1),
                     np.array(edge+[spec.maximum]), rng.integers(1, spec.maximum+1, count)])
                     ).astype(np.uint64)


def grid(spec):
    precision = spec.precision
    limit = min(16, spec.width)
    for d in (0, 1, 2):
        center = (precision+1)//(d+1)+1
        low = 4 if not d else max(4, min(limit-3, center-2))
        high = min(limit-int(bool(d)), 14 if not d else center+3)
        for k, b, g in product(range(low, high+1), range(precision+2, precision+7),
                               range(5) if d else (0,)):
            if not d:
                # The two consecutive normalized mantissas in this bin
                # have disjoint allowed intervals, regardless of precision.
                left = 1 << (spec.width-2)
                right = min(left+(1 << (spec.width-k))-1, spec.maximum)
                if (1-spec.epsilon)**2 * right > (1+spec.epsilon)**2 * left:
                    for lam in (1, 2, 4, 8, 16):
                        if lam < (1 << k):
                            yield Plan(V2, d, k, b, lam, g), "disjoint_constant_intervals"
                    continue
            for lam in (1, 2, 4, 8, 16):
                if lam >= (1 << k):
                    continue
                p = Plan(V2, d, k, b, lam, g)
                yield p, None
                for eager in ([False, True] if d == 2 else [False]):
                    for measure in ([False, True] if lam == 1 else [False]):
                        yield replace(p, variant=V3, eager=eager, measure=measure), None


def dominates(a, b):
    return a["Q_peak"] <= b["Q_peak"] and a["N_Toffoli"] <= b["N_Toffoli"]


def search(spec, domain):
    """Return all nondominated (Q, Toffoli) pairs on the enumerated grid.

    A row is pruned only by a passing row. Equal pairs retain one witness.
    Accuracy is invariant to lambda and the cleanup schedule.
    """
    plans, rows = [], []
    for p, why in grid(spec):
        row = dict(plan=asdict(p))
        if why:
            row["status"] = why
        else:
            row.update(predict(spec, p))
            plans.append((p, row))
        rows.append(row)
    screen = domain[::max(1, len(domain)//32768)]
    seen = {}
    fronts = {V2: [], V3: []}

    def passes(p):
        key = (p.degree, p.k, p.b, p.guard)
        if key in seen:
            return seen[key]
        for x in (screen, domain):
            worst = 0.
            for j in range(0, len(x), 262144):
                batch = x[j:j+262144]
                y = fixed(spec, p, batch)
                worst = max(worst, float(np.max(abs(np.sqrt(batch)*y /
                                        (1 << (p.b+spec.n_p)) - 1))))
                if worst >= spec.epsilon:
                    seen[key] = False, worst
                    return seen[key]
        seen[key] = True, worst
        return seen[key]

    for p, row in sorted(plans, key=lambda a: a[1]["C_fusion"]):
        front = fronts[p.variant]
        if any(dominates(r, row) for r in front):
            row["status"] = "dominated_or_equal"
            continue
        ok, worst = passes(p)
        row["observed_max_relative"] = worst
        row["status"] = "pareto" if ok else "error_witness"
        if ok:
            front.append(row)

    selected = []
    for d in (1, 2):
        k = min(spec.width-1, (spec.precision+1)//(d+1)+d)
        p = Plan(V1, d, k, spec.precision+5, guard=3)
        if k >= 4 and passes(p)[0]:
            selected.append(p)
    for front in fronts.values():
        if not front:
            raise ValueError("no feasible plan in grid")
        selected.append(Plan(**front[0]["plan"]))
    return selected, rows, fronts

