"""Rate-distortion ledger of the angle table (first-order, independent-rounding model).

Per-word stiffness (isotropic part, exact to 0.05 %):  h[b,k] = a[b,k]^2 * 4 ||Z_b||_F^2
Rounding word (b,k) with n bits costs  h * (pi/2^(n-1))^2 / 12  (n = 0: the angle is left unspecified;
we charge the same formula, which then over-estimates the harm of a free angle).
For a reference uniform precision b_ref the total first-order distortion is D_ref = sum h * 4^-b_ref (x const).
Question: how few table bits reach the SAME D_ref when precision may vary
   (i) per word (reverse water-filling, integer bits 0..b_max),
   (ii) per Givens column (one precision per tree edge, what a bit-plane loader can exploit directly),
   (iii) per row (one precision per vector)?
No integrals are needed (only u, w, tree).  Output: results/14_rate_distortion.json
"""
import importlib, sys
import fx_common as fx
import numpy as np
qt = importlib.import_module("05_quant_theory")

def alloc(h, d_ref, b_max, groups=None):
    """Integer greedy optimal allocation: repeatedly give one more bit to the item with the largest gain.
    groups: None (per word) or an integer label per word (all words of a group share the precision)."""
    if groups is None:
        hh = h.ravel().copy(); size = np.ones_like(hh)
    else:
        ng = int(groups.max()) + 1
        hh = np.bincount(groups.ravel(), weights=h.ravel(), minlength=ng); size = np.bincount(groups.ravel(), minlength=ng).astype(float)
    # equal-slope continuous solution then integer rounding by bisection on the slope:
    # item gets n bits iff gain of the n-th bit per table bit  (3/4) hh 4^-(n-1) / size  >= lam
    lo, hi = 1e-40, float(hh.max()) * 4
    for _ in range(200):
        lam = np.sqrt(lo * hi)
        n = np.floor(1.0 + 0.5 * np.log2(np.maximum(0.75 * hh / (size * lam), 1e-300)))
        n = np.clip(n, 0, b_max)
        d = float(np.sum(hh * 4.0 ** (-n)))
        if d > d_ref: hi = lam
        else: lo = lam
    n = np.clip(np.floor(1.0 + 0.5 * np.log2(np.maximum(0.75 * hh / (size * lo), 1e-300))), 0, b_max)
    return n, float(np.sum(n * size)), float(np.sum(hh * 4.0 ** (-n)))

out = {}
for name in (sys.argv[1:] or ["guarded_relaxed", "w12_13x127x33"]):
    u, w, edges = qt.load_basin(name)
    R, B, C = w.shape
    uf = u.reshape(R * B, fx.N)
    theta = fx.angles_from_vectors(uf, edges)
    a, _ = qt.incoming_amplitudes(theta, edges)
    s2 = np.zeros(R * B)
    for r in range(R):
        x = np.einsum("bc,bp,bq->cpq", w[r], u[r], u[r], optimize=True)
        z = np.einsum("bc,cpq->bpq", w[r], x, optimize=True)
        s2[r * B:(r + 1) * B] = 4.0 * np.sum(z * z, axis=(1, 2))
    h = a ** 2 * s2[:, None]                      # (rows, 75)
    nw = h.size
    col = np.tile(np.arange(h.shape[1]), (h.shape[0], 1))
    row = np.repeat(np.arange(h.shape[0])[:, None], h.shape[1], axis=1)
    res = {"shape": [R, B, C], "words": nw, "trace": float(h.sum())}
    for b_ref in (6, 7, 8):
        d_ref = float(h.sum() * 4.0 ** (-b_ref))
        entry = {"uniform_bits": b_ref * nw}
        for label, grp, bmax in (("per_word", None, b_ref + 3), ("per_column", col, b_ref + 3), ("per_row", row, b_ref + 3),
                                 ("per_word_cap_bref", None, b_ref)):
            n, bits, d = alloc(h, d_ref, bmax, grp)
            entry[label] = {"total_bits": bits, "bits_per_word": bits / nw, "fraction_of_uniform": bits / (b_ref * nw),
                            "distortion_ratio": d / d_ref}
            if grp is None:
                hist = np.bincount(n.astype(int), minlength=bmax + 1)
                entry[label]["histogram_bits"] = hist.tolist()
                entry[label]["words_with_zero_bits"] = int(hist[0])
            elif label == "per_column":
                entry[label]["column_bits"] = n.astype(int).tolist()
        res[f"b_ref_{b_ref}"] = entry
        print(name, "b_ref", b_ref, {k: (round(v["bits_per_word"], 3), round(v["distortion_ratio"], 3)) for k, v in entry.items() if isinstance(v, dict)})
    out[name] = res
    fx.dump_json(fx.HERE / "results" / "14_rate_distortion.json", out)

# ---- capped allocation (no word may exceed brot bits): bits saved versus allowed extra first-order distortion ----
capped = {}
for name in list(out.keys()):
    u, w, edges = qt.load_basin(name)
    R, B, C = w.shape
    uf = u.reshape(R * B, fx.N)
    theta = fx.angles_from_vectors(uf, edges)
    a, _ = qt.incoming_amplitudes(theta, edges)
    s2 = np.zeros(R * B)
    for r in range(R):
        x = np.einsum("bc,bp,bq->cpq", w[r], u[r], u[r], optimize=True)
        z = np.einsum("bc,cpq->bpq", w[r], x, optimize=True)
        s2[r * B:(r + 1) * B] = 4.0 * np.sum(z * z, axis=(1, 2))
    h = a ** 2 * s2[:, None]
    col = np.tile(np.arange(h.shape[1]), (h.shape[0], 1))
    rows = []
    for brot in (7, 8):
        d0 = float(h.sum() * 4.0 ** (-brot))
        for eps in (0.02, 0.05, 0.10, 0.25, 0.50, 1.00, 3.00):
            n, bits, d = alloc(h, d0 * (1 + eps), brot, None)
            nc, bitsc, dc = alloc(h, d0 * (1 + eps), brot, col)
            rows.append({"brot": brot, "extra_distortion": eps, "amplitude_factor": float(np.sqrt(1 + eps)),
                         "per_word_bits_per_word": bits / h.size, "per_column_bits_per_word": bitsc / h.size,
                         "per_word_histogram": np.bincount(n.astype(int), minlength=brot + 1).tolist()})
            print(name, rows[-1]["brot"], eps, round(rows[-1]["per_word_bits_per_word"], 3), round(rows[-1]["per_column_bits_per_word"], 3), rows[-1]["per_word_histogram"])
    capped[name] = rows
out["capped_allocation"] = capped
fx.dump_json(fx.HERE / "results" / "14_rate_distortion.json", out)
