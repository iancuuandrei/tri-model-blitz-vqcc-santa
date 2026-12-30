# SPDX-License-Identifier: Apache-2.0
from trials import *


def ordered(X, fan, seed):
    pairs = E.planes(X[:, 1:], fan, seed, 18, 3, 14)
    # Choose an early low flag with high coverage and precompute the
    # rank of the suffix at the projected high cut.
    best = None
    for key, plan in E.LOW:
        a = []
        b = []
        c = []
        t = key | {x ^ plan[2][2] for x in key}
        for p in pairs:
            (
                a
                if p[1] in key and p[2] in key
                else b
                if p[1] in t and p[2] in t
                else c
            ).append(p)
        cost = (-min(17, len(a)), -len(a) - len(b))
        if not best or cost < best[0]:
            best = cost, plan, [a, b, c]
    return seed, *best[1:]


def allpairs(X, fan, seed):
    sd, plan, groups = ordered(X, fan, seed)
    return sd, plan, [[], [], sum(groups, [])]


def sweep():
    import traceback

    for a, r, k, borrow, term, seed, cap, lock, rate in (
        [(1219, 30, k, 0, False, 184 + k, 15, 16, 0.8) for k in (0, 1, 5, 7, 11)]
        + [
            (a, r, 1, 0, False, 125, 14, 17, 1)
            for a in (1016, 1021)
            for r in (30, 24, 20)
        ]
        + [
            (1588, 30, 1, 4, False, 114, 19, 12, 4),
            (1501, 30, 1, 0, True, 115, 18, 11, 6),
        ]
    ):
        try:
            attempt(
                a,
                r,
                k,
                borrow,
                term,
                seed,
                cap,
                False,
                1,
                lock,
                rate,
                override=allpairs if borrow else ordered,
                name=f"sweep{a}_{r}_{k}",
            )
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    sweep()
