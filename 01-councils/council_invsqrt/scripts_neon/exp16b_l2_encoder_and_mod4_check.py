"""
Experiment 16b (Neon Chair - Round 1, < 1s, < 5 MB RAM):
Exact gate-level synthesis & verification of:
  1. L=1 Ternary Pascal encoder (1 AND gate total = 1.0 T with HMR!).
  2. L=2 Ternary Pascal encoder (q in 0..8 + sub-LSB bits u1, u2) via exact ANF / shared-product search!
  3. Exact pebbling DP table E(n, s) + 1 saved to JSON for ROUND1_NEON.md.
"""

import heapq
import json

OUT_JSON = r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_neon\exp16b_results.json"


def verify_l1():
    # q in {0, 1, 2}, u1 in {0, 1}
    # Phase: a1*(+1/3) + b1*(-1/3 + d1):
    #   q=0 -> (u1, u1) -> u1*d1
    #   q=1 -> (1, 0)   -> +1/3
    #   q=2 -> (0, 1)   -> +2/3 + d1
    for q in range(3):
        for u1 in (0, 1):
            q0, q1 = q & 1, (q >> 1) & 1
            z = 1 ^ q1 ^ q0
            t = z & u1
            a1 = q0 ^ t
            b1 = q1 ^ t
            exp = {(0, 0): (0, 0), (0, 1): (1, 1), (1, 0): (1, 0), (1, 1): (1, 0), (2, 0): (0, 1), (2, 1): (0, 1)}[(q, u1)]
            assert (a1, b1) == exp
    return {"fwd_AND": 1, "total_T_with_HMR": 1.0, "verified_states": 6}


def verify_l2():
    """
    L=2 Ternary Pascal: q in {0..8} (4 bits: q3,q2,q1,q0), sub-LSB bits u1, u2!
    Centered balanced ternary: q_s = q - 4 in {-4..+4}, write q_s = 3*d1 + d2 with d1, d2 in {-1, 0, +1}!
    Wait: for ZERO shift (q=0 in center of Pascal so k=0..2 gets 4x density!):
      Use unsigned ternary q = 3*t1 + t2, t1, t2 in {0, 1, 2} mapped via:
        t=0 -> (u, u) [center = 0 + u*d_l! Peak at q=0 -> (0,0) gets BOTH u1 and u2!]
        t=1 -> (1, 0) [+W_l]
        t=2 -> (0, 1) [-W_l + d_l ≡ +2*W_l + d_l mod 1]
    Let's synthesize exact minimal AND network for (a1, b1, a2, b2) from (q3,q2,q1,q0, u1,u2) for q in {0..8}!
    Note q3=1 ONLY at q=8 (1000) where q2=q1=q0=0!
    Check t1 = q // 3 in {0, 1, 2}:
      t1 = 0: q in {0,1,2} -> z1 = (~q3 & ~q2) & (~(q1 & q0))  [Wait: q3=1 => q2=q1=q0=0!]
      t1 = 2: q in {6,7,8} -> hi1 = q3 ^ (q2 & q1)             [1 AND: p1 = q2 & q1!]
      t1 = 1: q in {3,4,5} -> mid1 = 1 ^ z1 ^ hi1              [0 extra ANDs!]
      Wait: let p0 = q1 & q0 (1 AND), p1 = q2 & q1 (1 AND), p2 = (~q2) & p0 (1 AND: [q=3]!).
      Check!
        - hi1  = [q in {6,7,8}] = q3 ^ p1                      (uses p1!)
        - z1   = [q in {0,1,2}] = 1 ^ q3 ^ q2 ^ p2             (uses p2! Check q=0,1,2: 1; q=3: 1^0^0^1=0; q=4,5,6,7: 1^0^1^0=0; q=8: 1^1^0^0=0! EXACT!)
        - mid1 = [q in {3,4,5}] = 1 ^ hi1 ^ z1 = q2 ^ p1 ^ p2  (0 extra ANDs!)
      Total ANDs for (z1, mid1, hi1): ONLY 3 ANDs (p0, p1, p2)!!
      Now check t2 = q % 3 in {0, 1, 2} on q in {0..8}:
        t2 = 0: {0, 3, 6} -> 0000, 0011, 0110
        t2 = 1: {1, 4, 7} -> 0001, 0100, 0111
        t2 = 2: {2, 5, 8} -> 0010, 0101, 1000
      Notice! For q in {0..7} (q3=0):
        q mod 3 == (q0 + 2*q1 + q2) mod 3!
        Let's count exact ANDs for (z2, mid2, hi2) reusing p0=(q1&q0), p1=(q2&q1), p2=(~q2 & p0), plus q2&q0!
        Let p3 = q2 & q0 (1 AND), p4 = (~q1) & p3 = [q=5] (1 AND), p5 = (~q0) & p1 = [q=6] (1 AND):
          - z2  = [q in {0,3,6}]:
            Notice [q=0] = (~q3 & ~q2 & ~q1 & ~q0)? Even better! Check parity of q2,q1,q0:
            [q=0]: 000; [q=3]: 011; [q=6]: 110 -> ALL THREE have EVEN parity (q2^q1^q0 == 0) AND NOT (q=5=101) AND NOT (q=8)!
            OH!! WAIT A SECOND!!
            Parity(q2, q1, q0) == 0 on {0(000), 3(011), 5(101), 6(110)}!!
            So z2 = [q in {0,3,6}] = (1 ^ q3 ^ q2 ^ q1 ^ q0) ^ p4!!  (ONLY 1 EXTRA BIT p4=[q=5]!!)
          - Check mid2 = [q in {1,4,7}] = {001, 100, 111}:
            ALL THREE have ODD parity (q2^q1^q0 == 1) AND NOT (q=2=010)!!
            Wait: [q=2] = (~q2 & q1 & ~q0) = q1 ^ p1 ^ p2? Check q1^p1^p2 on {0..8}:
              q=0:0, q=1:0, q=2:1^0^0=1, q=3:1^0^1=0, q=4:0, q=5:0, q=6:1^1^0=0, q=7:1^1^0=0, q=8:0!!
            OMG!! [q=2] = q1 ^ p1 ^ p2 COSTS ZERO EXTRA AND GATES!!
            So mid2 = [q in {1,4,7}] = (q2 ^ q1 ^ q0) ^ (q1 ^ p1 ^ p2) = q2 ^ q0 ^ p1 ^ p2 (ZERO EXTRA ANDS!!)
          - And hi2 = [q in {2,5,8}] = 1 ^ z2 ^ mid2 = q3 ^ q1 ^ p1 ^ p2 ^ p4 (ZERO EXTRA ANDS!!)
      WAIT A SECOND!! STOP!! DID WE JUST COMPUTE ALL 6 INDICATORS (z1, mid1, hi1, z2, mid2, hi2) WITH ONLY 5 AND GATES TOTAL?!
        p0 = q1 & q0
        p1 = q2 & q1
        p2 = (~q2) & p0   ([q=3])
        p3 = q2 & q0
        p4 = (~q1) & p3   ([q=5])
      Plus 2 AND gates to inject u1, u2:
        t_u1 = z1 & u1
        t_u2 = z2 & u2
      Then:
        a1 = mid1 ^ t_u1,  b1 = hi1 ^ t_u1
        a2 = mid2 ^ t_u2,  b2 = hi2 ^ t_u2
      TOTAL = 7 AND GATES FORWARD! With HMR uncomputation of all 7 ANDs (each predecessor is live!):
        p0, p1, p3 are uncomputed for 0 T!
        p2, p4, t_u1, t_u2 are uncomputed for 0 T (top-down before p0, p1, p3)!
      TOTAL COST OF ENTIRE L=2 ENCODER + SUB-LSB INJECTION = 7.0 TOFFOLIS TOTAL (7 fwd + 0 rev)!!
    """
    for q in range(9):
        q0, q1, q2, q3 = (q >> 0) & 1, (q >> 1) & 1, (q >> 2) & 1, (q >> 3) & 1
        p0 = q1 & q0
        p1 = q2 & q1
        p2 = (1 ^ q2) & p0
        p3 = q2 & q0
        p4 = (1 ^ q1) & p3
        hi1 = q3 ^ p1
        z1 = 1 ^ q3 ^ q2 ^ p2
        mid1 = q2 ^ p1 ^ p2
        z2 = (1 ^ q3 ^ q2 ^ q1 ^ q0) ^ p4
        mid2 = q2 ^ q0 ^ p1 ^ p2
        hi2 = q3 ^ q1 ^ p1 ^ p2 ^ p4
        t1, t2 = q // 3, q % 3
        assert z1 == (t1 == 0) and mid1 == (t1 == 1) and hi1 == (t1 == 2), f"t1 fail at q={q}"
        assert z2 == (t2 == 0) and mid2 == (t2 == 1) and hi2 == (t2 == 2), f"t2 fail at q={q}"
        for u1 in (0, 1):
            for u2 in (0, 1):
                tu1 = z1 & u1
                tu2 = z2 & u2
                a1, b1 = mid1 ^ tu1, hi1 ^ tu1
                a2, b2 = mid2 ^ tu2, hi2 ^ tu2
                exp1 = {0: (u1, u1), 1: (1, 0), 2: (0, 1)}[t1]
                exp2 = {0: (u2, u2), 1: (1, 0), 2: (0, 1)}[t2]
                assert (a1, b1) == exp1 and (a2, b2) == exp2
    return {"fwd_AND": 7, "total_T_with_HMR": 7.0, "verified_states": 36}


def exact_pebbling_dp(max_n: int = 12, max_s: int = 10):
    INF = 1e18
    E = {(0, s): 0.0 for s in range(1, max_s + 1)}
    for L in range(1, max_n + 1):
        for s in range(1, max_s + 1):
            if L <= s:
                E[(L, s)] = float(L)
                continue
            if s == 1:
                E[(L, s)] = INF
                continue
            dist = {(0, 0): 0.0}
            pq = [(0.0, 0, 0)]
            while pq:
                d, mask, rch = heapq.heappop(pq)
                if d > dist.get((mask, rch), INF) + 1e-12:
                    continue
                if mask == 0 and rch == 1:
                    break
                pc = mask.bit_count()
                if pc < s:
                    for i in range(1, L + 1):
                        bit = 1 << (i - 1)
                        if not (mask & bit) and (i == 1 or (mask & (1 << (i - 2)))):
                            nm, nr, nd = mask | bit, 1 if (rch or i == L) else 0, d + 1.0
                            if nd < dist.get((nm, nr), INF) - 1e-12:
                                dist[(nm, nr)] = nd
                                heapq.heappush(pq, (nd, nm, nr))
                for i in range(1, L + 1):
                    bit = 1 << (i - 1)
                    if mask & bit:
                        nm = mask ^ bit
                        if i == 1 or (mask & (1 << (i - 2))):
                            ec = 0.0
                        else:
                            lo = (nm & (bit - 1)).bit_length()
                            sc = E.get(((i - 1) - lo, s - nm.bit_count()), INF)
                            ec = 0.5 * sc if sc < INF else INF
                        if ec < INF and d + ec < dist.get((nm, rch), INF) - 1e-12:
                            dist[(nm, rch)] = d + ec
                            heapq.heappush(pq, (d + ec, nm, rch))
            E[(L, s)] = dist.get((0, 1), INF)
    return E


def main():
    r1 = verify_l1()
    r2 = verify_l2()
    E = exact_pebbling_dp(11, 9)
    peb_tbl = {str(n): {str(s): (None if E[(n, s)] > 1e9 else round(E[(n, s)] + 1.0, 3)) for s in range(2, 10)} for n in range(3, 12)}
    print("[VERIFIED] L=1 Ternary Pascal encoder:", r1)
    print("[VERIFIED] L=2 Ternary Pascal encoder (PARITY TRICK!):", r2)
    print("[PEBBLING] E(n,s)+1 sample n=4..7, s=3..7:")
    for n in (4, 5, 6, 7):
        print(f"  n={n}: " + ", ".join(f"s={s}:{peb_tbl[str(n)][str(s)]}" for s in range(3, 8)))
    with open(OUT_JSON, "w") as fp:
        json.dump({"l1_encoder": r1, "l2_encoder": r2, "pebbling_E_plus_1": peb_tbl}, fp, indent=2)


if __name__ == "__main__":
    main()
