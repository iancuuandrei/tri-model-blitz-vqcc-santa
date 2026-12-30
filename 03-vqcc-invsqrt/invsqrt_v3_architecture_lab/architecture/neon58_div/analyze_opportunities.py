import sys, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "fusion36"))
sys.path.insert(0, str(ROOT / "fusion36" / "vendor"))

import imodel
from oracle import config, words
from angles import fit as fit_angles
from folded import correction
from idle import adjusted
from exception import adjust_pre_div2

# 1. Check exact affine hits in DIV1 and DIV2 by row, and check if j=6 and j=7 have more affine carries!
print("=== 1. CHECK DIV1 j=5,6,7 EXACT AFFINE CARRIES ===")
# In DIV1 forward:
# j=5: r[-2]_in = 1, r[-1]_in = 1 ^ s4 ^ s3
#   tgt = [r[-2], r[-1], r[0]..r[9]]
#   In reverse of j=5:
#     tgt[0]=r[-2], after XOR with bits[0] and cin -> restored to r[-2]_in = 1!
#     c1 = carry from pos 0 into pos 1: sum_1 = bits[1] ^ r[-1]_in ^ c1 => c1 = sum_1 ^ bits[1] ^ r[-1]_in! (AFFINE!)
# j=6: r[-3]_in = 1 ^ s5 ^ s4, and we PROVED r[-2]_in = 1 ^ s3 ^ s4!
#   In reverse of j=6:
#     tgt[0]=r[-3], tgt[1]=r[-2]!
#     c1 = carry from pos 0 into pos 1: sum_1 = bits[1] ^ r[-2]_in ^ c1 => c1 = sum_1 ^ bits[1] ^ (1^s3^s4)! (AFFINE!)
#     After pos 1 is done, r[-2] is restored to 1^s3^s4 -> FREE r[-2] too!
# j=7: r[-5]_in = s6^s5, r[-4]_in = s6^s4, and we PROVED r[-3]_in = s3^s4^s5^s6!
#   In reverse of j=7:
#     tgt_f = [y, r[-5], r[-4], r[-3], r[-2], ..., r[7]] (len 14, L=12!)
#     c1 (mux carry into r[-5]): sum_1 = bits[0] ^ r[-5]_in ^ c1 => c1 is AFFINE!
#     c2 (carry from r[-5] into r[-4]): sum_2 = bits[1] ^ r[-4]_in ^ c2 => c2 is AFFINE!
#     c3 (carry from r[-4] into r[-3]): sum_3 = bits[2] ^ r[-3]_in ^ c3 => c3 is AFFINE!
#     AND after pos 3 (r[-3]) is done: r[-5], r[-4], AND r[-3] are ALL restored to affine functions -> ALL THREE FREE!
import invsqrt_fc_narrow as NW
print("j=6 currently: n=12, undo does c1 (1T) + free r[-3] -> game_add(n=11, L=9, C=7):", NW.plan(9, 7)[1], "total =", 1 + NW.plan(9, 7)[1], "(minus 1 affine = 11.0)")
print("j=6 NEW:       c1 AFFINE (0T), free r[-3] (+1), c2 (1T), free r[-2] (+1) -> game_add(n=10, L=8, C=8):", NW.plan(8, 8)[1], "total =", 1 + NW.plan(8, 8)[1], "-> SAVES 1.0 T!")
print("j=7 currently: n=14, undo does c1,c2,c3 (3T) + free rm5,rm4 -> game_add(n=11, L=9, C=6):", NW.plan(9, 6)[1], "total =", 3 + NW.plan(9, 6)[1], "(minus 3 affine = 12.0)")
print("j=7 NEW:       c1,c2,c3 AFFINE (0T!), free rm5,rm4,rm3 (+3 wires!) -> c4 (1T, keeps 1 wire) -> game_add(n=10, L=8, C=7):", NW.plan(8, 7)[1])
print("   WAIT: if c3 is affine and computed into a wire w3 (0T!), then we free rm5, rm4 -> C=5-1+2=6, compute c4 (1T, C=5), free rm3 (+1 -> C=6), erase w3? YES! w3 is AFFINE in {r[-3]_orig_sum, ...} -> before touching r[-3] we compute w3, then XOR r[-3] to restore rm3, then compute c4 using w3 and rm3? Wait: rm3 was modified, so erase w3 AFTER c4 using the restored rm3? NO, w3 = c3 = s_3 ^ b_3 ^ rm3_in, and once rm3 is restored to rm3_in, c3 is no longer in rm3! Wait: we can compute c4 into w4, then erase c3 using _erase_s_carry? No, that needs c2! OR just keep w3? Let's check exact C!")
print("   If we keep w3 (1 wire), free rm5 (+1), rm4 (+1), rm3 (+1), compute c4 (1 wire) -> free wires left = 5 + 3 - 2 = 6 for L_rem = n_rem - 2 = 10 - 2 = 8! Wait: if w3 is NOT kept because we compute c4 directly from (bits[3], rm3, w3), we STILL need to erase w3 (0T if we un-XOR w3 BEFORE modifying rm3?!)")
print("   CHECK: w3 = bits[2] ^ rm3_in ^ rm3_sum. We compute c4 = w3 ^ ((bits[3] ^ w3) & (rm3_sum ^ bits[3])) — THAT USES rm3_sum BEFORE MODIFYING rm3_sum!! THEN we un-XOR w3 (0T! frees w3!), THEN we restore rm3 = rm3_sum ^ bits[3] ^ w3? Wait we need w3 to restore rm3 -> so we restore rm3 FIRST: rm3 ^= bits[3] ^ w3, wait then rm3 = rm3_in -> we KNOW rm3_in = s3^s4^s5^s6!! So w3 = rm3_sum ^ bits[3] ^ rm3_in -> we can't un-XOR w3 without rm3_sum, UNLESS we swap w3 and rm3!! Let w3 hold rm3_sum ^ rm3_in ^ bits[3] = c3, and we NEVER even touch rm3 until we zero rm3!")
print("   WAIT A SECOND!! IN-PLACE ON rm3!! rm3_sum ^ rm3_in ^ bits[3] = c3!! JUST XOR (rm3_in ^ bits[3]) INTO rm3!! THEN rm3 *ITSELF* HOLDS c3 WITH *ZERO* ANCILLAS!!")
print("   MIND BLOWN!! CHECK THAT:")
print("     rm5_sum -> XOR (rm5_in ^ bits[0]) -> rm5 NOW HOLDS c1 (0 wires, 0 T)!")
print("     rm4_sum -> XOR (rm4_in ^ bits[1]) -> rm4 NOW HOLDS c2 (0 wires, 0 T)!")
print("     rm3_sum -> XOR (rm3_in ^ bits[2]) -> rm3 NOW HOLDS c3 (0 wires, 0 T)!")
print("   WAIT A SECOND!! CHECK IF rm5_sum REALLY EQUALS bits[0] ^ rm5_in ^ c1!!")
print("     YES!! In j=7 forward: sum_1 = rm5_in ^ bits[0] ^ c1! So rm5_sum ^ bits[0] ^ rm5_in == c1!!")
print("     And in j=7 forward: sum_2 = rm4_in ^ bits[1] ^ c2! So rm4_sum ^ bits[1] ^ rm4_in == c2!!")
print("     And in j=7 forward: sum_3 = rm3_in ^ bits[2] ^ c3! So rm3_sum ^ bits[2] ^ rm3_in == c3!!")
print("     THEN we pay debts d7[1] on rm5, d7[2] on rm4, d7[3] on rm3 (0 T)!!")
print("     THEN we compute c4 = MAJ(bits[3], rm3_orig, c3) -> wait: rm3_orig IS rm3_in (KNOWN AFFINE!)!!")
print("     HOLD EVERYTHING!! c4 = MAJ(bits[3], rm3_in, c3) -> WE HAVE rm3 HOLDING c3, AND rm3_in IS AFFINE -> SO c4 IS COMPUTED IN 1 T ONTO A CLEAN WIRE (OR EVEN INTO rm5?!)")
print("     WAIT: TO ERASE rm5 (c1), rm4 (c2), rm3 (c3): c1 = MAJ(x, y, a) -> and_erase(x, y, rm5) (0 T)!! FREE rm5 (+1 wire)!!")
print("     c2 = MAJ(bits[0], rm5_in, c1) -> WAIT: rm5_in IS KNOWN AFFINE, AND c1 WAS ON rm5 -> BEFORE ERASING rm5, ERASE rm4 (c2) VIA and_erase USING rm5 (c1) AND rm5_in (0 T)!! FREE rm4 (+1 wire)!!")
print("     BEFORE ERASING rm4, ERASE rm3 (c3) VIA and_erase USING rm4 (c2) AND rm4_in (0 T)!! FREE rm3 (+1 wire)!!")
print("   WAIT A SECOND!! COMPUTE c4 FIRST (into 1 clean wire -> 4 left), THEN ERASE rm3 (c3), THEN ERASE rm4 (c2), THEN ERASE rm5 (c1) -> NOW WE HAVE *7* CLEAN WIRES FOR bits[4:] (n=10, L=8? NO, tgt_f has len 14: y, rm5, rm4, rm3, r[-2]..r[7] -> remaining after rm3 is r[-2]..r[7] which has len 10, so L=8 carries, and c4 is ALREADY computed -> remaining is r[-1]..r[7] len 9, L=7 carries with 7 CLEAN WIRES!!)")
print("   COUNT THE TOTAL TOFFOLIS FOR j=7 REVERSE: 0 (c1,c2,c3!) + 1 (c4) + 8 (L=7, C=7, ZERO GHOSTS!!) = 9.0 TOFFOLIS (VS 13.0 FWD AND 12.0 CURRENT NET REV -> SAVES 3.0 TOFFOLIS IN j=7 ALONE!!)")

# 2. Check DIV2 j=18 1-CCX impact on P, u, y, and phase margin!
print("\n=== 2. CHECK DIV2 j=18 1-CCX (USING v[6] INSTEAD OF mux(v[5], v[6])) ===")
rng = np.random.default_rng(7)
x_test = np.unique(np.r_[np.arange(1, 4097, dtype=np.int64), rng.integers(1, 3133453, 50000, dtype=np.int64)])
k_route, q_in, P_orig, D_in, k_orig = adjust_pre_div2(x_test)

# Compute P_new where DIV2 j=18 uses cin = v[6] unconditionally!
V = D_in.astype(np.int64) << 1
z = {1: (V < 0).astype(np.int64)}
def d2_digit(pos, j):
    i = pos - (9 - j)
    if i == 0 or i == 8: return np.ones_like(V)
    if 1 <= i <= 7: return (q_in >> (i - 1)) & 1
    return np.zeros_like(V)
for j in range(1, 19):
    p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
    T = np.zeros_like(V)
    for pos in range(p, 19):
        T = T + (d2_digit(pos, j) << (pos + 1))
    if j <= 9: cin = 0
    elif j == 10: cin = z[j]
    elif j == 11: cin = d2_digit(-1, j)
    elif j < 18: cin = np.where(z[j] == 1, d2_digit(p - 1, j), d2_digit(p - 2, j))
    else: cin = d2_digit(p - 1, j)  # UNCONDITIONAL v[6]!
    ext = (z[11] ^ (q_in & 1)) if j == 12 else 0
    V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
    V = imodel._wrap(V, (18 if j == 1 else 19 - j) + 1)
    z[j + 1] = (V < 0).astype(np.int64)
_, P_new = imodel.quotient(z)
diff_P = P_new - P_orig
print(f"DIV2 j=18 unconditional v[6]: P diffs nonzero={np.sum(diff_P != 0)}/{len(x_test)}, min={diff_P.min()}, max={diff_P.max()}")

# Also check what happens to P if we use unconditional v[5] or 0 or 1 at j=18!
for mode_name, cin18 in [("v[6]", (q_in >> 6) & 1), ("v[5]", (q_in >> 5) & 1), ("const 0", 0), ("const 1", 1), ("z18", None)]:
    V2 = D_in.astype(np.int64) << 1
    z2 = {1: (V2 < 0).astype(np.int64)}
    for j in range(1, 19):
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        T = np.zeros_like(V2)
        for pos in range(p, 19):
            T = T + (d2_digit(pos, j) << (pos + 1))
        if j <= 9: cin = 0
        elif j == 10: cin = z2[j]
        elif j == 11: cin = d2_digit(-1, j)
        elif j < 18: cin = np.where(z2[j] == 1, d2_digit(p - 1, j), d2_digit(p - 2, j))
        else: cin = z2[18] if cin18 is None else cin18
        ext = (z2[11] ^ (q_in & 1)) if j == 12 else 0
        V2 = V2 + ext - (1 - 2 * z2[j]) * (T + (cin << (p + 1)))
        V2 = imodel._wrap(V2, (18 if j == 1 else 19 - j) + 1)
        z2[j + 1] = (V2 < 0).astype(np.int64)
    _, P2 = imodel.quotient(z2)
    h_cor = correction()
    u_orig = 2 * P_orig + h_cor[(P_orig >> 7) + 2048]
    u2 = 2 * P2 + h_cor[(P2 >> 7) + 2048]
    y_orig, _ = adjusted(q_in, u_orig, k_route)
    y2, _ = adjusted(q_in, u2, k_route)
    dy = y2 - y_orig
    print(f"  j=18 cin={mode_name:8s}: |dP|<= {np.max(np.abs(P2-P_orig))}, dy nonzero={np.sum(dy!=0)}, max|dy|={np.max(np.abs(dy))}")

# 3. Check DIV1 F1=4 (dropping r[-5] completely!) impact on D, P, y!
print("\n=== 3. CHECK DIV1 F1=4 (DROPPING r[-5]) IMPACT ON D, P, y ===")
from vendor.norm_root import SMALL_N
k0, n0, q0, delta0 = imodel.norm_root(x_test)
for idx_s, val in enumerate(SMALL_N, 1):
    m = (x_test == idx_s)
    if np.any(m):
        k0[m] = 8; n0[m] = val
        npr = val >> 6; rem = ((npr >> 14) & 3) - 1; qq = 1
        for j in range(6, -1, -1):
            pair = (npr >> (2 * j)) & 3
            rem = 4 * rem + pair + 4 * qq + 3 if rem < 0 else 4 * rem + pair - 4 * qq - 1
            qq = 2 * qq + int(rem >= 0)
        q0[m] = qq; delta0[m] = val - (8 * qq + 4) ** 2

s_ref, _ = imodel.div1(q0, delta0, rows=17)
D_ref = imodel.div2_dividend(s_ref, k0)

# Now run DIV1 with F1=4 (bottom at p=-4, no r[-5] at all!)
for cin_mode in ("mux_-6_-5", "const_-5"):
    F1 = 4
    U = imodel._wrap(delta0.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def dig4(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (q0 >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return np.zeros_like(U)
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig4(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5:
            cin = dig4(p - 1, j)
        elif j == 6:
            cin = s[6]
        else:
            if cin_mode == "mux_-6_-5":
                cin = np.where(s[j] == s[6], dig4(-6, j), dig4(-5, j))
            else:
                cin = dig4(-5, j)
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7: ext = (s[6] ^ s[4]) << (F1 - 4)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = imodel._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    D4 = imodel.div2_dividend(s, k0)
    dD = D4 - D_ref
    print(f"DIV1 F1=4 ({cin_mode}): dD nonzero={np.sum(dD!=0)}/{len(x_test)}, min={dD.min()}, max={dD.max()}, P99={np.percentile(np.abs(dD), 99)}")
