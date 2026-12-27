# SPDX-License-Identifier: Apache-2.0
"""Per-circuit screening for the clean SelectCopy and paired families.

The SelectCopy comparison is deliberately optimistic: free phase repair,
perfect column packing, and a rank lower bound for each residual slice.
Losers don't need KMB emission. These are construction-specific comparisons.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from route import N, carry, delta, gauge, read


def rank(a):
    # GF(2) elimination with the entire row domain in a Python integer.
    piv = {}
    for col in np.packbits(a.T, axis=1):
        m = int.from_bytes(col.tobytes(), "little")
        while m:
            k = m.bit_length()
            if k not in piv:
                piv[k] = m
                break
            m ^= piv[k]
    return len(piv)


def front(d):
    w = d["W"]
    mask = np.r_[np.ones(N, bool), (np.abs(w).max(-1) > 0).ravel()]
    z = gauge(d["angle_words"], d["tree_edges"], int(d["bits"]))
    order = np.argsort(-(np.abs(w).max(-1) > 0).sum(1))
    idx = np.arange(len(mask) - N).reshape(w.shape[:2])[order]
    idx = np.r_[np.arange(N), N + idx.ravel()]
    idx = idx[
        np.r_[
            np.arange(N),
            N
            + np.argsort(~mask[idx[N:]].reshape(w.shape[:2]), axis=1, kind="stable").ravel()
            + np.repeat(np.arange(len(w)) * w.shape[1], w.shape[1]),
        ]
    ]
    return z[idx], mask[idx]


def gray_order(z, mask, batch, B):
    # Gray traversal on a fixed sample of bit planes, separately within each group.
    diff = delta(z, batch)
    key = np.zeros(len(z), np.uint64)
    for k in range(min(56, diff.shape[0] * batch)):
        key = (key << 1) | ((diff[k // batch, :, k % batch].astype(np.uint64) >> (k % 7)) & 1)
    out = z.copy()
    for lo, hi in [(0, N)] + [(lo, lo + B) for lo in range(N, len(z), B)]:
        ids = np.nonzero(mask[lo:hi])[0] + lo
        code = key[ids].copy()
        for shift in (1, 2, 4, 8, 16, 32):
            code ^= code >> shift
        out[ids] = z[ids[np.argsort(code)]]
    return out


def transitions(diff):
    bits = np.unpackbits(diff.astype(np.uint8), axis=2)
    return int(np.count_nonzero(bits[:, 1:] ^ bits[:, :-1]))


def profiles(a, mask, n, work):
    # First cared lane supplies T0. Omit all-DC blocks. Missing lanes use T0.
    m = a.shape[1]
    result = {}
    for fold in range(5):
        lam = 1 << fold
        extra = (-len(a)) % lam
        valid = np.pad(mask, (0, extra)).reshape(-1, lam)
        live = valid.any(1)
        high = int(live.sum())
        ladder = max(0, n - fold - 1, fold - 1)
        if work < ladder:
            continue
        v = np.pad(a, ((0, extra), (0, 0))).reshape(-1, lam, m)[live]
        vmask = valid[live]
        anchor = v[np.arange(high), vmask.argmax(1)]
        diff = (v ^ anchor[:, None, :]) & vmask[:, :, None]
        # Instead of lane j=0 omitted when invalid, move any missing-base
        # coefficient to zero. At valid lane 0 the difference is always zero.
        ranks = [rank(diff[:, k, :]) for k in range(1, lam)]
        result[lam] = dict(
            blocks=high,
            ladder=ladder,
            ranks=ranks,
            setup=max(0, high - (n - fold) - 1) + max(0, lam - fold - 1),
        )
    return result


def plans(info, m, work):
    # If the rank of an m-column lane is d, deleting m-c columns
    # reduces rank by at most m-c. Charge only that optimistic rank.
    dp = [(0, [])] + [(10**10, []) for _ in range(m)]
    single = {}
    for lam, profile in info.items():
        one = sum(profile["ranks"])
        single[lam] = profile["setup"] + one if profile["ladder"] + one <= work else None
    for end in range(1, m + 1):
        for width in range(1, end + 1):
            for lam, profile in info.items():
                tmp = sum(max(0, d - m + width) for d in profile["ranks"])
                if tmp + profile["ladder"] > work:
                    continue
                cost = dp[end - width][0] + profile["setup"] + tmp
                if cost < dp[end][0]:
                    dp[end] = (cost, dp[end - width][1] + [[lam, width]])
    return (None if dp[m][0] >= 10**10 else dp[m][0]), dp[m][1], single


def paired_screen(active, bits, batch, n):
    # Relaxed cost of the same disjoint-pair schedule, without steering.
    # Allow more than 64 high states as an optimistic extension.
    candidates = []
    for high in range(32, 130, 2):
        low = max(64, (active + high - 1) // high)
        if low > 127 or low - 7 + (high - 1).bit_length() - 1 > 128 - n - bits * batch:
            continue
        base = low - 7 + high - 2
        t = base + high // 2 * (bits - 1) * batch
        candidates.append((t, high, low))
    return min(candidates) if candidates else None


def race(src, out):
    d = read(src)
    z, mask = front(d)
    bits = int(d["bits"])
    n = (len(z) - 1).bit_length()
    results = []
    for batch in range(1, (128 - n) // bits + 1):
        work = 128 - n - batch * bits
        words = carry(z, d["tree_edges"], bits, batch)
        raw = delta(words, batch)
        gray = delta(gray_order(words, mask, batch, d["W"].shape[1]), batch)
        front_change = transitions(raw[:, mask])
        gray_change = transitions(gray[:, mask])
        test = raw if front_change <= gray_change else gray
        programs = []
        for k, table in enumerate(test):
            binary = (
                ((table[..., None] >> np.arange(bits - 1)) & 1).astype(np.uint8).reshape(len(z), -1)
            )
            binary = binary[:, np.any(binary[mask], axis=0)]
            m = binary.shape[1]
            info = profiles(binary, mask, n, work)
            value, plan, single = plans(info, m, work)
            programs.append(
                dict(
                    k=k,
                    columns=m,
                    selectcopy_floor=value,
                    single=single,
                    split=plan,
                    lane_ranks={str(lam): p["ranks"] for lam, p in info.items()},
                )
            )
        pair = paired_screen(int(mask.sum()), bits, batch, n)
        combined = (
            None
            if any(v["selectcopy_floor"] is None for v in programs)
            else 2 * sum(v["selectcopy_floor"] for v in programs)
        )
        rec = dict(
            batch=batch,
            work=work,
            program_count=len(test),
            front_changes=front_change,
            gray_changes=gray_change,
            selectcopy_optimistic=combined,
            paired_without_steering=2 * len(test) * pair[0] if pair else None,
            paired_dimensions=pair[1:] if pair else None,
        )
        print(rec, flush=True)
        results.append(dict(**rec, programs=programs))
    Path(out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    race(**vars(ap.parse_args()))
