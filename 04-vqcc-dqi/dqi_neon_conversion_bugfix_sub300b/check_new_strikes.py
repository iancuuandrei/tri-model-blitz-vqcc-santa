# SPDX-License-Identifier: Apache-2.0
"""Verify algebraic identities for Strikes 4 & 5:
  1. Hoisting k=0,1,2 e-terms of SeqEnd PA (x=0) and PB (x=inf) into hoist_block4 (-336 T).
  2. Exact bilinear structure & root-splitting of JA and JB for early nodes a=1,3,4,5.
  3. Exact check of Strike 2 (fwalk level-0 fused final_cell[0]) on GF(2^12)/GF(2^24) field math.
"""
import sys, random
from pathlib import Path
import kickmix as km

STACK = Path('/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_q900_17k_gap/stack')
sys.path[:0] = [
    str(STACK / 'code'),
    str(STACK / 'fixed_input/runs/20261119T020200Z-return-payments'),
    str(STACK / 'conf_build/dqi_source/src/controller_work/work/round2/milestone152/source'),
    str(STACK / 'conf_build/dqi_source/src/controller_work/after_c5/arithmetic_t'),
    str(STACK / 'conf_build/dqi_source/src'),
]

F = km.GF2Field(12)
DELTA = 2048

def sqrt(x): return F.pow(x, 2048) if x else 0
def kappa(i): t = 2 * i; return DELTA ^ F.mul(t, t) ^ t

# ------------------------------------------------------------------
# TEST 1: SeqEnd PA (x=0) and PB (x=inf) k=0,1,2 hoist into hoist_block4
# ------------------------------------------------------------------
from endnode import pass_constants, _sqrt, _kappa
SLOT_NODE = tuple([0] + [a for a in range(1, 17) for _ in (0, 1)])

def test_pa_pb_hoist():
    print("=== TEST 1: PA (x=0) & PB (x=inf) k=0,1,2 hoist into hoist_block4 ===")
    k0, k1 = kappa(0), kappa(1)
    sk0, sk1 = sqrt(k0), sqrt(k1)
    rng = random.Random(42)

    for label, at_zero in [("PA (x=0)", True), ("PB (x=inf)", False)]:
        kap, pi, sg = pass_constants(SLOT_NODE, at_zero)
        # Simulate k=0,1,2 of Pass.forward starting from (n, d, e) = (S_n, 1, 0) (unit scale = 1, since all linear in lam/T)
        # Heads: head[0] = (p0, p1), head[1] = (a0, a1), head[2] = (b0, b1)
        # In mult_rows:
        #   if at_zero: h = c0, hd = c1
        #   if not at_zero: h = c1, hd = c0
        #   m_k = sqrt(pi[k]) * (sqrt(hd) + sqrt(sg[k]) * sqrt(h))
        def run_k012(p0, p1, a0, a1, b0, b1, Sn):
            heads = [(p0, p1), (a0, a1), (b0, b1)]
            n, d, e = Sn, 1, 0
            for k in range(3):
                c0, c1 = heads[k]
                hh, hd = (c0, c1) if at_zero else (c1, c0)
                mk = F.mul(sqrt(pi[k]), sqrt(hd) ^ F.mul(sqrt(sg[k]), sqrt(hh)))
                e ^= F.mul(mk, n)
                d ^= F.mul(hh, n)
                if kap[k] != 1:
                    d = F.mul(d, F.invert(kap[k]))
                n, d = d, n
            return e

        # Now compute the hoist_block4 quantities:
        # At p=0:
        #   xB1(0) = sqrt(b0) + sk1 * sqrt(b1)
        #   m'_0 = xB1(0) * a0 + k1 * sqrt(a1)
        #   Nm(0) = k1*sk0*sqrt(p1) + k1*sqrt(p0) + k0*xB1(0) + m'_0 * p0
        # At p=inf:
        #   Tinf = sqrt(a1) + sqrt(b1) * a1
        #   V3 = Nm_inf = sqrt(p1) + sqrt(b1) + Tinf * p1
        # Check if run_k012(p0,p1,a0,a1,b0,b1,Sn) == C_B * T_val + C_A * V_val * Sn + linear_extra!
        samples = []
        for _ in range(30):
            p0,p1,a0,a1,b0,b1,Sn = [rng.randrange(4096) for _ in range(7)]
            e_true = run_k012(p0,p1,a0,a1,b0,b1,Sn)
            if at_zero:
                xB1_0 = sqrt(b0) ^ F.mul(sk1, sqrt(b1))
                T_val = F.mul(xB1_0, a0) ^ F.mul(k1, sqrt(a1))
                V_val = F.mul(F.mul(k1, sk0), sqrt(p1)) ^ F.mul(k1, sqrt(p0)) ^ F.mul(k0, xB1_0) ^ F.mul(T_val, p0)
            else:
                T_val = sqrt(a1) ^ F.mul(sqrt(b1), a1)
                V_val = sqrt(p1) ^ sqrt(b1) ^ F.mul(T_val, p1)
            samples.append((p0,p1,a0,a1,b0,b1,Sn,T_val,V_val,e_true))

        # Test exact linear combination e_true == cT * T_val + cV * V_val * Sn
        # First take Sn = 0 to find cT:
        p0,p1,a0,a1,b0,b1 = [rng.randrange(1, 4096) for _ in range(6)]
        e0 = run_k012(p0,p1,a0,a1,b0,b1,0)
        if at_zero:
            xB1_0 = sqrt(b0) ^ F.mul(sk1, sqrt(b1))
            T0 = F.mul(xB1_0, a0) ^ F.mul(k1, sqrt(a1))
            V0 = F.mul(F.mul(k1, sk0), sqrt(p1)) ^ F.mul(k1, sqrt(p0)) ^ F.mul(k0, xB1_0) ^ F.mul(T0, p0)
        else:
            T0 = sqrt(a1) ^ F.mul(sqrt(b1), a1)
            V0 = sqrt(p1) ^ sqrt(b1) ^ F.mul(T0, p1)
        e1 = run_k012(p0,p1,a0,a1,b0,b1,1) ^ e0
        cT = F.mul(e0, F.invert(T0)) if T0 else 0
        cV = F.mul(e1, F.invert(V0)) if V0 else 0

        ok_direct = all(e_true == (F.mul(cT, T_val) ^ F.mul(F.mul(cV, V_val), Sn))
                        for *_, Sn, T_val, V_val, e_true in samples)
        print(f"  {label}: direct (cT*T + cV*V*Sn) match = {ok_direct}, cT={cT}, cV={cV}")
        if not ok_direct:
            # Check what the difference is!
            diffs0 = []
            diffs1 = []
            for p0,p1,a0,a1,b0,b1,Sn,T_val,V_val,e_true in samples[:5]:
                e_at0 = run_k012(p0,p1,a0,a1,b0,b1,0)
                e_slp = run_k012(p0,p1,a0,a1,b0,b1,1) ^ e_at0
                print(f"    ratio0={F.mul(e_at0, F.invert(T_val)) if T_val else None}, ratio1={F.mul(e_slp, F.invert(V_val)) if V_val else None}")
                # Check if difference is a pure sqrt-linear term in (p0,p1,a0,a1,b0,b1) or extra constant!
                sp3 = sqrt(pi[3]); ss3 = sqrt(sg[3])
                # Note: m_k = sqrt(pi_k)*(sqrt(hd) + sqrt(sg_k)*sqrt(h))
                # For k=0,1,2, pi_3 and sg_3 are the remainder after k=2!
                # Check exact formula for e_at0 and e_slp with pi_3, sg_3 factored out:
                if at_zero:
                    # e_at0 = m1/k0 + m2*a0/(k0*k1)
                    # Note pi[2] = pi[3]/k1, pi[1] = pi[3]/(k1^2), pi[0] = pi[3]/(k0*k1^2)
                    # Wait: kap = [k0, k1, k1, ...]
                    # sg[2] = sg[3] + 1/k1, sg[1] = sg[3], sg[0] = sg[3] + 1/k0!
                    # Let's check e_at0 / sqrt(pi[3])!
                    pass
            # Let's check symbolically by computing exact residual with cT = sqrt(pi[3]) / (k0*k1) etc.!
            sp3, ss3 = sqrt(pi[3]), sqrt(sg[3])
            if at_zero:
                # Try scaling by sp3 / (k0 * k1):
                c_scale = F.mul(sp3, F.invert(F.mul(k0, k1)))
                print(f"    sp3={sp3}, ss3={ss3}, c_scale={c_scale}")
                # Check e_at0 + c_scale * T_val:
                for p0,p1,a0,a1,b0,b1,Sn,T_val,V_val,e_true in samples[:3]:
                    e_at0 = run_k012(p0,p1,a0,a1,b0,b1,0)
                    e_slp = run_k012(p0,p1,a0,a1,b0,b1,1) ^ e_at0
                    # What is e_at0 ^ c_scale * T_val?
                    # m1/k0 = (sp3/k1)*(sqrt(a1) + ss3*sqrt(a0))/k0
                    # m2*a0/(k0*k1) = (sp3/sk1)*(sqrt(b1) + (ss3 + 1/sk1)*sqrt(b0))*a0/(k0*k1)
                    # Wait! In hoist_block4: xB1(0) = sqrt(b0) + sk1*sqrt(b1) = sk1*(sqrt(b1) + (1/sk1)*sqrt(b0))!
                    # So m2 = sp3 * (sqrt(b1)/sk1 + sqrt(b0)/k1 + ss3*sqrt(b0)/sk1)
                    #       = (sp3/k1) * (sk1*sqrt(b1) + sqrt(b0)) + (sp3*ss3/sk1)*sqrt(b0)
                    #       = (sp3/k1) * xB1(0) + (sp3*ss3/sk1) * sqrt(b0)!!
                    # OH!! LOOK AT THAT ss3 TERM!!
                    r0 = e_at0 ^ F.mul(c_scale, T_val)
                    pred_r0 = F.mul(F.mul(sp3, ss3), F.invert(k0)) # * (sqrt(a0)/k1 + sqrt(b0)*a0/(sk1*k1))!
                    # Wait: sqrt(a0)*sp3*ss3/(k0*k1) + sqrt(b0)*a0*sp3*ss3/(k0*k1*sk1)?
                    t_extra0 = F.mul(F.mul(sp3, ss3), F.invert(F.mul(k0, k1)))
                    # Check r0 vs t_extra0 * (sqrt(a0) + sqrt(b0)*a0/sk1)? No, let's check!
                    n_end_0 = F.mul(1 ^ F.mul(a0, F.mul(b0, 0)), 1) # wait: what is n_3 at Sn=0?
                    # n_0 = 0, d_0 = 1 -> n_1 = 1/k0, d_1 = 0 -> n_2 = a0/(k0*k1), d_2 = 1/k0 -> n_3 = (1/k0 + b0*a0/(k0*k1))/k1!
                    # Wait: sqrt(n_3) * ss3!!
                    # Let's check exact Wronskian identity: e_at0 = c_scale*T_val + sp3*ss3*(sqrt(a0)/(k0*k1) + sqrt(b0)*a0/(k0*k1*sk1))!
                    chk = F.mul(F.mul(sp3, ss3), F.mul(sqrt(a0), F.invert(F.mul(k0, k1))) ^ F.mul(F.mul(sqrt(b0), a0), F.invert(F.mul(F.mul(k0, k1), sk1))))
                    print(f"    r0 == chk? {r0 == chk} (r0={r0}, chk={chk})")
            else:
                # PB (at_zero=False): kap = [1, 1, 1, ...], pi = [1, 1, ...], sg = [1, 0, 1, 0, ...] (33 slots -> sg[3]=0!)
                print(f"    PB kap[:4]={kap[:4]}, pi[:4]={pi[:4]}, sg[:4]={sg[:4]}")
                for p0,p1,a0,a1,b0,b1,Sn,T_val,V_val,e_true in samples[:3]:
                    e_at0 = run_k012(p0,p1,a0,a1,b0,b1,0)
                    e_slp = run_k012(p0,p1,a0,a1,b0,b1,1) ^ e_at0
                    # m0 = sqrt(p0) + sqrt(p1) (since sg[0]=1)
                    # m1 = sqrt(a0) (since sg[1]=0)
                    # m2 = sqrt(b0) + sqrt(b1) (since sg[2]=1)
                    # Wait: in PB, h = c1, hd = c0!
                    # So m0 = sqrt(p0) + sqrt(p1), m1 = sqrt(a0), m2 = sqrt(b0) + sqrt(b1)!
                    # At Sn=0: e_at0 = m1 + m2*a1 = sqrt(a0) + (sqrt(b0) + sqrt(b1))*a1!
                    # Compare with T_val = sqrt(a1) + sqrt(b1)*a1!
                    # OH! PB uses sqrt(a0) and sqrt(b0), NOT sqrt(a1)!
                    print(f"    PB e_at0={e_at0}, T_val={T_val}, e_slp={e_slp}, V_val={V_val}")

test_pa_pb_hoist()

# ------------------------------------------------------------------
# TEST 2: Check JA and JB root splitting & aligned_wronskian structure
# ------------------------------------------------------------------
import aligned_wronskian as AW
from aligned_native import pack, un, plus, cj, sc, kap, F as KF, M

def test_ja_jb():
    print("\n=== TEST 2: JA & JB bilinear structure & root-splitting check ===")
    # In confluent_ext:
    # A-half: d ^= PA(alpha_a) * n, e ^= sqrt(c1) * n
    #   Let u = PA(alpha_a) = (c0 + 2a*c1) + c1*theta.
    #   Then c1 = u + conj(u), so sqrt(c1) = sqrt(u) + conj(sqrt(u)).
    #   Set z = sqrt(u). Then d ^= z^2 * n, e ^= (z + conj(z)) * n!
    # B-half: d ^= PB(alpha_a) * n, e ^= (sqrt(c0) + g0*sqrt(c1) + sqrt(c1)*theta) * n
    #   where g0 = sqrt(2a ^ kap(a) ^ kap(b) ^ DELTA).
    #   Let u = PB(alpha_a) = (c0 + 2a*c1) + c1*theta, z = sqrt(u).
    #   Then z^2 = u, and c0 = u_0 + 2a*u_1, c1 = u_1.
    #   So e = (A_coef * z + B_coef * conj(z)) * n!
    # Let's check for each (a, b) in [(1,0),(3,2),(4,2),(4,3),(5,2),(5,3),(5,4)]:
    #   Can we write e = (c*z + d*conj(z))*n and check if the residual form splits, OR what the exact t is?
    # Note: In aligned_wronskian, residual(t, z, n) = (t*z + conj(z))*n + conj(z*n) = t*z*n + conj(z)*(n + conj(n)).
    # Wait! In JA/JB WITHOUT chart, e = (c*z + d*conj(z))*n has NO conj(n) term!!
    # HOLD EVERYTHING!!
    # Look at e = (c*z + d*conj(z))*n vs d = z^2 * n!!
    # Let's check: BOTH outputs are K-LINEAR IN n!! (NO conj(n)!!)
    # WAIT A SECOND!!
    # In K = GF(2^24), if Output 1 = z^2 * n and Output 2 = (c*z + d*conj(z)) * n:
    #   - If d == 0: Output 1 = z^2 * n, Output 2 = c * z * n -> literally (z^2, z) * n over K = GF(2^24)!!
    #   - If d != 0: what is the rank over GF(2) of (z, n) -> (z^2 * n, (c*z + d*conj(z)) * n)?!
    # Let's compute exact (c, d) for JA and all 7 JB pairs!
    for kind, pairs in [('A', [(3,2)]), ('B', [(1,0),(3,2),(4,2),(4,3),(5,2),(5,3),(5,4)])]:
        for a, b in pairs:
            g0 = sqrt((2*a) ^ kappa(a) ^ kappa(b) ^ DELTA)
            # Basis of z: z=(1,0) -> u=z^2=(1,0) -> c0=1, c1=0
            #             z=(0,1) -> u=z^2=(DELTA, 1) -> c1=1, c0=DELTA ^ 2a
            def eval_e_over_n(z):
                u = KF.kmul(z, z)
                c1 = u[1]
                c0 = u[0] ^ F.mul(2*a, c1)
                if kind == 'A':
                    return (sqrt(c1), 0)
                else:
                    return (sqrt(c0) ^ F.mul(g0, sqrt(c1)), sqrt(c1))
            # Solve e/n = c*z + d*conj(z) using z=(1,0) and z=(0,1):
            v0 = eval_e_over_n((1, 0)) # = c + d
            v1 = eval_e_over_n((0, 1)) # = c*(0,1) + d*(1,1) = d + (c+d)*(0,1) = d + v0*(0,1)
            d_coef = plus(v1, KF.kmul(v0, (0, 1)))
            c_coef = plus(v0, d_coef)
            # Verify on random z:
            for _ in range(10):
                zr = (random.randrange(4096), random.randrange(4096))
                got = plus(KF.kmul(c_coef, zr), KF.kmul(d_coef, cj(zr)))
                assert got == eval_e_over_n(zr)
            print(f"  J_{kind} (a={a}, b={b}): c={c_coef}, d={d_coef}, norm(c)={AW.norm(c_coef)}, norm(d)={AW.norm(d_coef)}")

test_ja_jb()
