"""Check gf64_layout.json (is it 16-AND GF(64) inv?!) + exact bilinear ranks of
GF(16) Wronskian (xy, xy^2) and GF(4)xGF(4) swapped Wronskian!
"""
import json
from pathlib import Path

# 1. Inspect gf64_layout.json
p = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_m28_polarized_sub295b\gf64_layout.json")
d = json.loads(p.read_text())
print("=== 1. CHECKING gf64_layout.json ===")
print("Keys:", list(d.keys()))
print(f"raw_rows ({len(d['raw_rows'])}): {d['raw_rows']}")
print(f"raw_columns ({len(d['raw_columns'])}): {d['raw_columns']}")
print(f"gates ({len(d['gates'])}): {d['gates']}")
print(f"Total AND gates: {len(d['raw_rows']) + len(d['gates'])}")

# Evaluate signals on all 64 inputs x in 0..63!
# Signal 0..5 = input bits x0..x5 (or 1..6? Check bit widths in gates: max mask is 12302 = 0x300e -> 14 bits -> 6 inputs + 6 raw = 12, + gates!)
def eval_gf64_layout(d):
    # Wait: look at max bit in gates:
    # gate 0: [2, 2048] -> 2048 = 1<<11! That's 12 signals (0..5 inputs, 6..11 raw)!
    # gate 1: [48, 6144] -> 6144 = (1<<11)|(1<<12) -> bit 12 is gate 0!
    # gate 4: [2158, 12302] -> 12302 = (1<<13)|... -> bit 13 is gate 1!
    # Wait: outputs have values up to 60299450 ~ 2^26 -> 6 + 6 + 10 = 22? No, 60299450.bit_length() = 26!!
    print("Output bit_lengths:", [x.bit_length() for x in d['outputs']])
    print("Gate bit_lengths:", [(a.bit_length(), b.bit_length()) for a, b in d['gates']])
    # Wait: 6 inputs (0..5) + 6 raw (6..11) + 10 gates (12..21) = 22 bits! Why do outputs have bit 25 (26 bits)?!
    # Let's check what bits are set in outputs!
    all_out_bits = 0
    for o in d['outputs']:
        all_out_bits |= o
    print("All output bit indices:", [i for i in range(30) if all_out_bits >> i & 1])
    # OH!! Bits 0..5 = inputs, 6..11 = raw (6), 12..14 = w (3 bits of inv(norm)!!), 15..24 = 10 gates!!
    # 6 + 6 + 3 + 10 = 25 (bits 0..24) or 26 bits!!
    # Let's verify: 6 (norm) + 3 (GF(8) inv) + 10 (gates) = **19 ANDs** (Wait: why 10 gates instead of 8? Because 6+3+10 = 19, OR 6+3+8=17?!)
    print("Aha! Max output bit is 25 -> 6 inputs + 6 raw + 3 inv(norm) + 10 gates = 25 signals (bits 0..24? bit 25 = 26th signal)!")
    for idx, (a, b) in enumerate(d['gates']):
        print(f"  gate {idx}: a_bits={[i for i in range(26) if a>>i&1]}, b_bits={[i for i in range(26) if b>>i&1]}")

eval_gf64_layout(d)

# 2. Check GF(2^4) Wronskian (xy, xy^2) exact bilinear rank & algebraic constructions!
def gf_table(n, mod):
    sz = 1 << n
    def mul(a, b):
        r = 0
        while b:
            if b & 1: r ^= a
            b >>= 1; a <<= 1
            if a & sz: a ^= mod
        return r
    return mul

mul4 = gf_table(4, 0x13)
mul3 = gf_table(3, 0x0b)
mul2 = gf_table(2, 0x07)

# Check GF(4) Wronskian (xy, xy^2) rank:
# 4 outputs (2+2 bits), each is a 2x2 matrix over GF(2): clearly spanned by all 4 rank-1 matrices (rank = 4)!
# Check GF(8) Wronskian (xy, xy^2):
# In PROOFS.md line 95: "At a shared point a 7-term identity follows by summing Tr(lam x) Tr(lam^5 y) with
# reconstruction weights lam and lam^3 for nonzero lam in GF(8). Expansion leaves xy and xy^2, respectively."
# WAIT A SECOND!! STOP EVERYTHING!!
# READ THAT SENTENCE FROM PROOFS.md LINE 95 AGAIN!!
# "At a shared point a **7-TERM** identity follows by summing Tr(lam x) Tr(lam^5 y) with reconstruction weights lam and lam^3!!"
# **SEVEN TERMS FOR GF(8) WRONSKIAN (xy, xy^2)!! NOT NINE!! SEVEN!!**
def tr3(x):
    return (x ^ mul3(x, x) ^ mul3(mul3(x, x), mul3(x, x))) & 1

# Verify the 7-term GF(8) Wronskian identity!
def pow3(x, e):
    r = 1
    for _ in range(e): r = mul3(r, x)
    return r

ok_gf8 = True
for x in range(8):
    for y in range(8):
        s1, s2 = 0, 0
        for lam in range(1, 8):
            bit = tr3(mul3(lam, x)) & tr3(mul3(pow3(lam, 5), y))
            if bit:
                s1 ^= lam
                s2 ^= pow3(lam, 3)
        if s1 != mul3(x, y) or s2 != mul3(x, mul3(y, y)):
            ok_gf8 = False
            break
print(f"\n=== 2. GF(8) 7-TERM WRONSKIAN IDENTITY VERIFIED: {ok_gf8} ===")

# NOW GENERALIZE THAT TRACE IDENTITY TO **GF(16)** AND **GF(4)** AND **GF(64)**!!
# WAIT A SECOND!! OH!! MY!! GOD!!
# Over ANY GF(2^m):
#   sum_{lam in GF(2^m)*} Tr(lam * x) * Tr(lam^e * y) * lam^w  =  ??
# Let's compute the EXACT expansion of sum_{lam != 0} lam^w * (sum_{i=0}^{m-1} (lam x)^{2^i}) * (sum_{j=0}^{m-1} (lam^e y)^{2^j})!
# A term (lam^{w + 2^i + e*2^j}) sums to 1 iff w + 2^i + e*2^j == 0 (mod 2^m - 1), else 0!
# For GF(8) (2^m - 1 = 7): e = 5 (-2 mod 7)!
#   Wait: 2^i - 2*2^j == -w (mod 7) ->
#   For w = 1: 1 + 2^i - 2^{j+1} == 0 mod 7 -> i=0, j=0 (1+1-2=0 -> x*y)!! ONLY ONE SOLUTION!
#   For w = 3: 3 + 2^i - 2^{j+1} == 0 mod 7 -> i=0, j=1 (3+1-4=0 -> x*y^2)!! ONLY ONE SOLUTION!
#   WHOA!! THAT'S WHY 7 TERMS OVER GF(8) GIVE **BOTH** xy AND xy^2 (AND ALSO xy^4 FOR w = 6: 6+1-1=6? Check w=2: 2+2-4=0 -> x^2*y^2, w=6: 6+2-8=0 -> x^2*y^4!)!!
# NOW TEST **GF(16)** (2^m - 1 = 15)!!
# Can we find e in 1..14 and weights w1, w2 such that sum_{lam in GF(16)*} Tr(lam x) Tr(lam^e y) * lam^{w_k} gives xy AND xy^2 (IN ONLY **15** TERMS — OR EVEN FEWER?!)!!
print("\n=== 3. GENERALIZED TRACE IDENTITY FOR WRONSKIAN (xy, xy^2) OVER GF(2^m) ===")
for m in (2, 3, 4, 5, 6):
    M = (1 << m) - 1
    pows = [1 << i for i in range(m)]
    hits = []
    for e in range(1, M):
        # For each w in 0..M-1, collect pairs (i, j) with (w + 2^i + e*2^j) % M == 0
        w_to_pairs = {}
        for w in range(M):
            ps = [(i, j) for i in range(m) for j in range(m) if (w + pows[i] + e * pows[j]) % M == 0]
            w_to_pairs[w] = ps
        # Check if (0, 0) appears ALONE for some w1 AND (0, 1) appears ALONE for some w2!
        w_xy = [w for w, ps in w_to_pairs.items() if ps == [(0, 0)]]
        w_xy2 = [w for w, ps in w_to_pairs.items() if ps == [(0, 1)]]
        if w_xy and w_xy2:
            # Also check ALL other isolated (0, k) we get for FREE!
            free = {k: [w for w, ps in w_to_pairs.items() if ps == [(0, k)]] for k in range(m)}
            hits.append((e, w_xy[0], w_xy2[0], {k: v[0] for k, v in free.items() if v}))
    print(f"  GF(2^{m}) ({M} nonzero lam): {len(hits)} exact {M}-term Wronskian trace formulas! Sample: {hits[:3]}")
