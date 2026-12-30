# SPDX-License-Identifier: Apache-2.0
from sweep import *
import traceback


def trial(a, r, k, seed, cap=15, speed=0.8, term=False, borrow=0, name="joint"):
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
            16,
            speed,
            override=ordered,
            name=f"{name}{a}_{r}_{k}_{seed}",
        )
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    for k in (0, 1, 5, 7, 11):
        for sd in (184 + k, 273 + k):
            trial(1219, 30, k, sd)
    for a in (1016, 1021):
        for r in (30, 24):
            for sd in (125, 381):
                trial(a, r, 1, sd)
    for sd in (112,):
        trial(1501, 30, 1, sd, 18, 6, True)
