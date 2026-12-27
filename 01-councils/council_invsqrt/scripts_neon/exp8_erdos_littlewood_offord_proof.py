"""
Experiment 8 (Neon Chair - Round 1):
Exact Numerical Table for the Erdos-Littlewood-Offord Phase-Amplification Bound g(m)
and Comparison of Non-Dyadic Phase Encodings (Fibonacci/Pisot, Cantor, NAF, Small-Prime Bases, Ternary Pascal).
"""
import json, math

OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\exp8_results.json"

rows = []
print("=== ERDOS-LITTLEWOOD-OFFORD PEAK AMPLIFICATION PER ROTATION g(m) ===")
for m in [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20]:
    c_mid = math.comb(m, m // 2)
    # Peak density gain over uniform: (m+1) * C(m, floor(m/2)) / 2^m
    gain = (m + 1) * c_mid / (2.0 ** m)
    g_per_bit = gain ** (1.0 / m)
    bits_saved_per_rot = math.log2(g_per_bit)
    rows.append({
        "m": m, "base_b": m + 1, "central_binom": c_mid,
        "peak_density_gain": round(gain, 5),
        "g_per_rot": round(g_per_bit, 6),
        "bits_saved_per_rot": round(bits_saved_per_rot, 5),
    })
    print(f"  m={m:2d} (base b={m+1:2d}): C(m,m/2)={c_mid:6d} | gain={gain:6.4f}x | "
          f"g(m)={g_per_bit:.6f} (+{bits_saved_per_rot:.4f} bits/rot)")

# Check Pisot / Fibonacci golden ratio phi = (1+sqrt(5))/2
phi = (1.0 + math.sqrt(5.0)) / 2.0
pisot_R = math.ceil(31.0 / math.log2(phi))
print(f"\nFibonacci/Pisot base phi={phi:.6f}: log2(phi)={math.log2(phi):.5f} -> needs R >= {pisot_R} rotations!")

with open(OUT_JSON, "w") as fp:
    json.dump({"elo_table": rows, "pisot_R_min": pisot_R}, fp, indent=2)
