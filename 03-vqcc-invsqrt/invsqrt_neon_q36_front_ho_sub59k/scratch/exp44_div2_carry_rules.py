"""Test ALL 0-AND affine carry rules in DIV2 j=18, 17, 16, 15, 14, 13, 12 using work_cr/explore.cpp!
Remember:
  - Dropping the AND in DIV2 j=18 (i=6) saves -2.00 T in do_j18() PLUS -1.00 T in keep_count (5->6) = -3.00 T!
  - Dropping the AND in DIV2 j=17..12 (i=5..0) saves -2.00 T each (1 fwd + 1 rev)!
  - Also test PAIRS of rows (e.g., j=18 + j=17)!
"""
import sys, math, json
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import explore
from searchfit import charge

t = explore.init()
base = explore.test(t)
print("BASE:", base, flush=True)
base_cr = charge(33, base['margin'])

# Test DIV2 j=18 (i=6), j=17 (i=5), j=16 (i=4), j=15 (i=3), j=14 (i=2), j=13 (i=1), j=12 (i=0)
# Note: in explore.cpp, code in 1..16 is c0 ^ c1*a ^ c2*b ^ c3*z (0-AND affine carry rule!).
# code in 17..32 also uses ref = z12!
hits = []
for i, j_row in [(6, 18), (5, 17), (4, 16), (3, 15), (2, 14), (1, 13), (0, 12)]:
    dT = -3.0 if j_row == 18 else -2.0
    for code in range(1, 33):
        o = [0] * 14
        o[i] = code
        r = explore.test(t, o)
        if not r.get('rejected', True) and r.get('margin', -1) > 0:
            cr = charge(33, r['margin'])
            drot = cr - base_cr
            net = dT + drot
            print(f"  PASS DIV2 j={j_row} (i={i}) code={code:2d}: margin={r['margin']:10d} cr={cr:.4f} dRot={drot:+.4f} dT={dT:+.2f} NET={net:+.4f}", flush=True)
            hits.append((net, j_row, i, code, r['margin'], cr))

print("\nSorted DIV2 single-row 0-AND carry hits:")
for h in sorted(hits):
    print(" ", h)

# Also check if DIV2 j=18 + j=17 BOTH 0-AND passes!
j18_hits = [h for h in hits if h[1] == 18]
j17_hits = [h for h in hits if h[1] == 17]
if j18_hits and j17_hits:
    print("\nTesting DIV2 j=18 + j=17 combined (-5.00 T!):")
    for _, _, _, c18, _, _ in sorted(j18_hits)[:5]:
        for _, _, _, c17, _, _ in sorted(j17_hits)[:5]:
            o = [0] * 14; o[6] = c18; o[5] = c17
            r = explore.test(t, o)
            if not r.get('rejected', True) and r.get('margin', -1) > 0:
                cr = charge(33, r['margin'])
                drot = cr - base_cr
                print(f"  PASS j18={c18} + j17={c17}: margin={r['margin']} cr={cr:.4f} dRot={drot:+.4f} NET={-5.0 + drot:+.4f}", flush=True)
