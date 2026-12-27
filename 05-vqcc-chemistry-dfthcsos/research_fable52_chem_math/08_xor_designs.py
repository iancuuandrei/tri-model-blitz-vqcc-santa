"""Search GF(2)-linear address-compression designs: rows shared along cosets a ^ K of the flat address.

For a nominal shape (R, B) and kernel K = span(masks) this counts
  n_distinct       two-body rows the loader really has to produce
  distinct_pairs   unordered pairs {u, v} that co-occur in at least one group  (capacity proxy)
  dup_slots        slots wasted because two slots of the SAME group share a row
Pure combinatorics, no integrals.  Output: results/08_xor_designs.json
"""
import itertools, json, sys
import numpy as np
import fx_common as fx

N = 76

def stats(R, B, masks):
    """Exact combinatorics of the coset design on the real address layout a = 76 + rho*B + b.

    A two-body slot whose coset contains a ONE-BODY address (a < 76) would have to carry that h1' eigenvector
    (T must be constant on cosets for T = D o L to hold).  Such slots are counted as `forced` and are
    conservatively treated as wasted: they are removed from the pair count.
    Returns (n_distinct_two_body_rows, distinct_pairs, duplicate_slots_inside_groups, forced_slots).
    """
    n_addr = N + R * B
    span = {0}
    for k in masks:
        span |= {s ^ k for s in span}
    span = sorted(span)
    a = np.arange(N, n_addr)
    key = a.copy()
    forced = np.zeros(a.size, dtype=bool)
    for s in span[1:]:
        x = a ^ s
        forced |= x < N
        ok = (x >= N) & (x < n_addr)
        key = np.where(ok & (x < key), x, key)
    key = np.where(forced, -1, key)
    uniq, inv = np.unique(key, return_inverse=True)
    ids = inv.reshape(R, B)
    has_forced = uniq[0] == -1
    n = int(uniq.size - (1 if has_forced else 0))
    codes = []
    dup = 0
    for r in range(R):
        row = ids[r]
        if has_forced:
            row = row[row != 0]
        u = np.unique(row)
        dup += row.size - u.size
        i, j = np.triu_indices(u.size, 1)
        codes.append(u[i].astype(np.int64) * (uniq.size + 1) + u[j])
    pairs = np.unique(np.concatenate(codes)).size
    return n, pairs, dup, int(forced.sum())


def main():
    """Targeted search: random kernels of dimension 1..3 (fast), plus the unshared reference."""
    out = {}
    shapes = [(9,127),(10,127),(11,127),(12,127),(13,127),(16,127),(20,127),(26,127),(22,95),(31,63),(48,63),(64,63)]
    rng = np.random.default_rng(5)
    for R, B in shapes:
        bits = int(np.ceil(np.log2(N + R * B)))
        full = R * B * (B - 1) // 2
        best = {"unshared": {"n": R * B, "pairs": full, "pairs_per_row": round(full / (R * B), 2)}}
        for dim in (1, 2, 3):
            cand = []
            for _ in range(220):
                ks = [int(x) for x in rng.integers(1, 1 << bits, size=dim)]
                if len(set(ks)) < dim or (dim == 3 and (ks[0] ^ ks[1]) == ks[2]):
                    continue
                n, p, d, f = stats(R, B, ks)
                cand.append((p / n, n, p, d, ks, f))
            cand.sort(reverse=True)
            best[f"dim{dim}_top"] = [{"masks": r[4], "n": r[1], "rows_total": r[1] + N, "pairs": r[2], "dup": r[3],
                                      "pairs_per_row": round(r[0], 2), "pair_eff": round(r[2] / full, 4),
                                      "terms_2p_plus_n": 2 * r[2] + r[1], "forced_onebody_slots": r[5],
                                      "id_bits": int(np.ceil(np.log2(r[1] + N)))} for r in cand[:3]]
        out[f"{R}x{B}"] = best
        print(R, B, "bits", bits, "unshared n", R * B, "pairs", full, "terms", R * B * B)
        for key in ("dim1_top", "dim2_top", "dim3_top"):
            print("   ", key, best[key][0])
        sys.stdout.flush()
        fx.dump_json(fx.HERE / "results" / "08_xor_designs.json", out)

main()
