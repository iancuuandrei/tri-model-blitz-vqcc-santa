"""VERIFY THE U5 = [f0, f1, f2, f3, f1&f2] (ONLY 1 NONLINEAR PRODUCT! -2.0 T!) 17-SWITCH SHIFT NETWORK FOR L=11, K=9!
And immediately check its exact 5-wire scale erasure cost (targeting -2.0 to -4.75 T in Reverse NORM!!)!"""
import numpy as np

def u5_vec(k):
    f0, f1, f2, f3 = k & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1
    return [f0, f1, f2, f3, f1 & f2]

def mask_of(fn):
    return sum((fn(k) & 1) << k for k in range(10))

U5 = [mask_of(lambda k, j=j: u5_vec(k)[j]) for j in range(5)]

def in_u5(m):
    for bits in range(1 << 5):
        v = 0
        for j in range(5):
            if (bits >> j) & 1: v ^= U5[j]
        if v == m:
            return [j for j in range(5) if (bits >> j) & 1]
    return None

# Build the exact 17-switch rev_all route using ONLY U5!
# Forward order:
#   Stage 0 (mod-2 rev_all): (0,9),(2,7),(4,5),(6,3),(8,1) with f0!
#   Stage 1 (L=5 on odd {1,3,5,7,9}, mapping idx i -> 2*i+1):
#     (0,4)->(1,9): 0b0101010110 = f0^f1^f2^f3
#     (1,3)->(3,7): 0b0101011010 = f0^f2^f3^f12  (let's test k=8!)
#     (2,4)->(5,9): 0b0000111100 = f1^f2
#     (1,2)->(3,5): 0b0000001100 = f1^f12
#     (3,4)->(7,9): 0b0011001100 = f1
#   Stage 2 (L=6 on even {0,2,4,6,8,10}, mapping idx i -> 2*i):
#     (0,1)->(0,2):  0b1001100110 = f0^f1
#     (2,3)->(4,6):  0b1101100110 = f0^f1^f3
#     (4,5)->(8,10): 0b1101100110 = f0^f1^f3
#     (0,4)->(0,8):  0b0101010110 = f0^f1^f2^f3
#     (1,5)->(2,10): 0b0101011010 = f0^f2^f3^f12
#     (2,4)->(4,8):  0b0000111100 = f1^f2
#     (3,5)->(6,10): 0b0011110000 = f2

rt_u5 = [
    # Stage 0: rev_all mod-2
    (0, 9, mask_of(lambda k: k & 1)),
    (2, 7, mask_of(lambda k: k & 1)),
    (4, 5, mask_of(lambda k: k & 1)),
    (6, 3, mask_of(lambda k: k & 1)),
    (8, 1, mask_of(lambda k: k & 1)),
    # Stage 1: L=5 odd {1,3,5,7,9}
    (1, 9, 0b0101010110),
    (3, 7, 0b0101011010),
    (5, 9, 0b0000111100),
    (3, 5, 0b0000001100),
    (7, 9, 0b0011001100),
    # Stage 2: L=6 even {0,2,4,6,8,10}
    (0, 2,  0b1001100110),
    (4, 6,  0b0101100110),  # bit 9 is don't care! f0^f1^f3 -> IN U5!
    (8, 10, 0b1001100110),  # bit 8 is don't care! f0^f1    -> IN U5!
    (0, 8,  0b0101010110),
    (2, 10, 0b0101011010),
    (4, 8,  0b0000111100),
    (6, 10, 0b0011110000),
]

print("=== VERIFYING U5 (1 PRODUCT ONLY!!) 17-SWITCH SHIFT NETWORK ===")
for idx, (a, b, m) in enumerate(rt_u5):
    u_idxs = in_u5(m)
    assert u_idxs is not None, f"sw {idx} not in U5: {bin(m)}"
    print(f"  sw {idx:2d}: ({a:2d},{b:2d}) U5={u_idxs} m={m:010b}")

for k in range(10):
    st = list(range(11 - k)) + [None] * k
    for a, b, m in rt_u5:
        if (m >> k) & 1: st[a], st[b] = st[b], st[a]
    assert st == [None] * k + list(range(11 - k)), f"FWD FAILED at k={k}: {st}"
    for a, b, m in reversed(rt_u5):
        if (m >> k) & 1: st[a], st[b] = st[b], st[a]
    assert st == list(range(11 - k)) + [None] * k, f"REV FAILED at k={k}: {st}"

print("\n*** 100% VERIFIED FOR ALL k = 0..9!! ONLY 1 NONLINEAR PRODUCT (f1 & f2)!! ***")
print("Wait: ALSO CHECK HOW MANY FREE WIRES WE NOW HAVE IN REVERSE NORM: 36 - 22 - 5 = 9 FREE WIRES!!")

# NOW CHECK HOW TO ERASE THE 5 WIRES [f0, f1, f2, f3, f1&f2] (= [P_8, P_6, P_4, P_2, f0])!!
# Look at the 5 wires:
#   q8 = P_8 = f3
#   q6 = P_6 = f3 ^ (f1 & f2)
#   q4 = P_4 = f2 ^ f3
#   q2 = P_2 = f1 ^ f2 ^ f3 ^ (f1 & f2)
#   f0 = (P_1^P_2) ^ (P_3^P_4) ^ (P_5^P_6) ^ (P_7^P_8) ^ P_9
# WAIT A SECOND!! CHECK WHAT `f0` EQUALS AFTER XORING `P_1, P_2, P_4, P_6, P_8`!!
#   f0_odd = f0 ^ P_1 ^ P_2 ^ P_4 ^ P_6 ^ P_8 = P_3 ^ P_5 ^ P_7 ^ P_9!!
# HOLD EVERYTHING!! STOP!! FREEZE!!
# Look at the 5 wires to erase:
#   1. f0_odd = P_3 ^ P_5 ^ P_7 ^ P_9
#      - Notice: P_3 = P_2 & (~x16 & ~x17), P_5 = P_4 & (~x12 & ~x13),
#                P_7 = P_6 & (~x8 & ~x9),   P_9 = P_8 & (~x4 & ~x5)!
#      - WAIT A SECOND!! ALL FOUR OF P_2, P_4, P_6, P_8 ARE LIVE WHEN WE MEASURE f0_odd!!
#      - Wait: if we erase f0_odd via 4 CCZs, that's 4 * 0.5 = 2.0 T... UNLESS WE RECORD SWITCH DIFFERENCES
#        (WE HAVE 9 FREE WIRES!!) TO MAKE SOME/ALL OF P_3, P_5, P_7, P_9 DEGREE 2 (0 T)!!
#   2. EVEN BETTER!! Check the EVEN thresholds q8=P_8, q6=P_6, q4=P_4, q2=P_2!
#      - P_8 = P_7 & (~x6 & ~x7) = P_6 & (~x8 & ~x9) & (~x6 & ~x7)!
#      - Wait: P_7 is NOT a wire in U5 (neither are P_5, P_3)!
#      - SO IF WE DON'T HAVE (a7, b7), P_8 = P_6 & (~x8&~x9&~x6&~x7) is degree 5!
#      - WAIT A SECOND!! CAN WE RECORD (a8,b8), (a7,b7), (a6,b6), (a5,b5), (a4,b4), (a3,b3), (a2,b2), (a1,b1)
#        FROM U5 SWITCHES (WE HAVE 9 FREE ANCILLA WIRES!!) SO THAT ALL 5 WIRES ERASE IN <= 2.75 T?!
# Let's check RIGHT NOW what switch differences rt_u5 (and ALL other U5 routes!) produce!!

def lane_sym_rev(rt):
    sw_sym = [[0]*10 for _ in range(len(rt))]
    for k in range(10):
        st = [0]*k + [1 << i for i in range(11 - k)]
        for i in range(len(rt) - 1, -1, -1):
            a, b, m = rt[i]
            if (m >> k) & 1:
                sw_sym[i][k] = st[a] ^ st[b]
                st[a], st[b] = st[b], st[a]
        assert st == [1 << i for i in range(11 - k)] + [0]*k
    x_sym = [[(1 << p) if p < 11 - k else 0 for k in range(10)] for p in range(11)]
    return x_sym, sw_sym

ex, es = lane_sym_rev(rt_u5)
print("\n=== Symbolic k-supports of rt_u5 switches (reverse order) ===")
for i in range(16, -1, -1):
    a, b, m = rt_u5[i]
    ks = [k for k in range(10) if es[i][k]]
    print(f"  sw{i:2d} ({a:2d},{b:2d}) U5={in_u5(m)} live_ks={ks}")
