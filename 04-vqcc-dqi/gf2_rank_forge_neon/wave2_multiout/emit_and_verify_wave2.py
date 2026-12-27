"""Wave-2 Official Kickmix (.kmx / .kmb) Emitter & Verifier (WSL2 kickmix 1.0.0)!
Emits clean zero-ancilla CX/CCX circuits for ALL 8 Wave-2 world-record multi-output primitives,
verifies every .kmb in official kickmix.Simulator (ALL basis pairs + 8,192 random dirty-target shots,
0 value errors, 0 phase errors, exact Toffoli count), and writes wave2_receipts.json!"""
import hashlib, json, random, sys, time
from pathlib import Path
import numpy as np
import kickmix as km

OUT = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/gf2_rank_forge_neon/wave2_multiout")
SEEDS = OUT / "seeds"
MOD12 = 0x1053

def gf_mul(a, b, n, mod):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a >> n: a ^= mod
    return r

def gf_pow(a, e, n, mod):
    r = 1
    while e:
        if e & 1: r = gf_mul(r, a, n, mod)
        a = gf_mul(a, a, n, mod); e >>= 1
    return r

def fmul(a, b): return gf_mul(a, b, 12, MOD12)
def fsq(a): return fmul(a, a)
def kmul(x, y):
    a0, a1, b0, b1 = x & 4095, x >> 12, y & 4095, y >> 12
    hh = fmul(a1, b1)
    return (fmul(a0, b0) ^ fmul(hh, 2048)) | ((fmul(a0, b1) ^ fmul(a1, b0) ^ hh) << 12)
def ksq(x): return kmul(x, x)
def kconj(n):
    n0, n1 = n & 4095, n >> 12
    return (n0 ^ n1) | (n1 << 12)

M4 = [[gf_mul(a, b, 2, 0x7) for b in range(4)] for a in range(4)]

def bits_of(x: int):
    out = []
    while x:
        lb = x & -x
        out.append(lb.bit_length() - 1)
        x ^= lb
    return out

def load_gf2_terms(path: Path):
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    nu, nv, nw, R = map(int, lines[0].split())
    terms = [tuple(int(tok, 16) for tok in ln.split()) for ln in lines[1:1 + R]]
    assert len(terms) == R
    return nu, nv, nw, terms

def emit_and_verify_terms(name: str, desc: str, nu: int, nv: int, nw: int, terms, truth_fn, source_label: str,
                          n_rand: int = 8192, exhaustive_all_inputs: bool = False):
    t0 = time.time()
    R = len(terms)
    Q = nu + nv + nw

    # 1. Exact algebraic verification on ALL nu * nv basis pairs
    for i in range(nu):
        for j in range(nv):
            got = 0
            for u, v, w in terms:
                if ((u >> i) & 1) and ((v >> j) & 1): got ^= w
            exp = truth_fn(1 << i, 1 << j)
            assert got == exp, f"{name}: basis ({i},{j}) mismatch!"

    # 2. Emit clean zero-ancilla CX/CCX circuit (exact dirty-target accumulator semantics!)
    b = km.CircuitBuilder()
    b.set_max_qubits(Q)
    qa = b.alloc_qubits(nu)
    qb = b.alloc_qubits(nv)
    qc = b.alloc_qubits(nw)
    kmx_lines = []
    for u, v, w in terms:
        ia = bits_of(u); ib = bits_of(v); ic = bits_of(w)
        assert ia and ib and ic
        for k in ia[1:]:
            b.cx(qa[k], qa[ia[0]]); kmx_lines.append(f"CX q{k} q{ia[0]}")
        for k in ib[1:]:
            b.cx(qb[k], qb[ib[0]]); kmx_lines.append(f"CX q{nu+k} q{nu+ib[0]}")
        for k in ic[1:]:
            b.cx(qc[ic[0]], qc[k]); kmx_lines.append(f"CX q{nu+nv+ic[0]} q{nu+nv+k}")
        b.ccx(qa[ia[0]], qb[ib[0]], qc[ic[0]])
        kmx_lines.append(f"CCX q{ia[0]} q{nu+ib[0]} q{nu+nv+ic[0]}")
        for k in reversed(ic[1:]):
            b.cx(qc[ic[0]], qc[k]); kmx_lines.append(f"CX q{nu+nv+ic[0]} q{nu+nv+k}")
        for k in reversed(ib[1:]):
            b.cx(qb[k], qb[ib[0]]); kmx_lines.append(f"CX q{nu+k} q{nu+ib[0]}")
        for k in reversed(ia[1:]):
            b.cx(qa[k], qa[ia[0]]); kmx_lines.append(f"CX q{k} q{ia[0]}")

    circ = b.finish_circuit()
    kmb_path = OUT / f"{name}.kmb"
    kmx_path = OUT / f"{name}.kmx"
    circ.to_file(str(kmb_path), format="kmb")
    circ.to_file(str(kmx_path), format="kmx")

    # Reload from actual .kmb file (end-to-end binary serialization check!)
    circ_reloaded = km.Circuit.from_file(str(kmb_path))
    stats = circ_reloaded.operation_statistics()
    assert circ_reloaded.num_qubits == Q
    assert stats.num_toffoli_like == R

    # 3. Official kickmix.Simulator verification!
    rng = random.Random(20261225 + R)
    cases = []
    if exhaustive_all_inputs:
        for av in range(1 << nu):
            for bv in range(1 << nv):
                cases.append((av, bv, rng.getrandbits(nw)))
                cases.append((av, bv, rng.getrandbits(nw)))
    else:
        for i in range(nu):
            for j in range(nv):
                cases.append((1 << i, 1 << j, rng.getrandbits(nw)))
        for _ in range(n_rand):
            cases.append((rng.getrandbits(nu), rng.getrandbits(nv), rng.getrandbits(nw)))

    total_shots = len(cases)
    val_errs = 0; phase_errs = 0; sim_tof = 0
    wires = km.array([km.q(q) for q in range(Q)])
    for off in range(0, total_shots, 4096):
        chunk = cases[off:off + 4096]
        bs = len(chunk)
        st = np.zeros((Q, bs), dtype=np.bool_)
        exp = np.zeros((Q, bs), dtype=np.bool_)
        for s_idx, (av, bv, cv) in enumerate(chunk):
            yv = cv ^ truth_fn(av, bv)
            for k in range(nu):
                bit = bool((av >> k) & 1)
                st[k, s_idx] = bit; exp[k, s_idx] = bit
            for k in range(nv):
                bit = bool((bv >> k) & 1)
                st[nu + k, s_idx] = bit; exp[nu + k, s_idx] = bit
            for k in range(nw):
                st[nu + nv + k, s_idx] = bool((cv >> k) & 1)
                exp[nu + nv + k, s_idx] = bool((yv >> k) & 1)
        sim = km.Simulator(batch_size=bs, seed=42 + off, counting_operations=True)
        sim.write_across_shots(wires, st)
        sim.do(circ_reloaded)
        act = sim.read_across_shots(wires)
        val_errs += int(np.any(act != exp, axis=0).sum())
        phase_errs += int(np.sum(sim.read_phase_flipped_across_shots()))
        sim_tof += int(sim.operation_statistics().num_toffoli_like)

    assert val_errs == 0 and phase_errs == 0, f"{name}: val_errs={val_errs} phase_errs={phase_errs}"
    assert sim_tof == R * total_shots
    kmb_sha = hashlib.sha256(kmb_path.read_bytes()).hexdigest()
    kmx_sha = hashlib.sha256(kmx_path.read_bytes()).hexdigest()
    dt = time.time() - t0
    rec = {
        "name": name, "description": desc, "dims": f"{nu}x{nv}->{nw}",
        "qubits": Q, "ancillas": 0, "toffoli_ccx": R, "cx_gates": len(kmx_lines) - R,
        "basis_pairs_verified": nu * nv, "total_kickmix_shots": total_shots,
        "exhaustive_inputs": exhaustive_all_inputs,
        "value_errors": val_errs, "phase_errors": phase_errs,
        "kmb_file": str(kmb_path), "kmx_file": str(kmx_path),
        "kmb_sha256": kmb_sha, "kmx_sha256": kmx_sha,
        "source_terms": source_label, "verify_seconds": round(dt, 2),
    }
    print(f"[KICKMIX 0/0 ERR] {name}: Q={Q} (0 anc) T={R} CX={len(kmx_lines)-R} | shots={total_shots} | sha={kmb_sha[:16]} ({dt:.2f}s)", flush=True)
    return rec

def main():
    receipts = []

    # 1. WORLD RECORD: Fused GF(2^24) terminal_jet = 216 T (vs 252 T SOTA => -36 T, -14.3%!)
    nu, nv, nw, t216 = load_gf2_terms(SEEDS / "terminal_jet_elliptic_216T.txt")
    receipts.append(emit_and_verify_terms(
        "terminal_jet_gf24_elliptic_216T_zeroanc",
        "Fused GF(2^24) dual-number terminal_jet (s,a)x(u,w)->(s*u, s*w+a*u) via maximal supersingular E/GF(16): y^2+y=x^3+8 (#E=25, 24 rational pts); -36 T (-14.3%) vs 252-T SOTA",
        nu, nv, nw, t216,
        lambda z, y: kmul(z & 0xffffff, y & 0xffffff) | ((kmul(z & 0xffffff, y >> 24) ^ kmul(z >> 24, y & 0xffffff)) << 24),
        "seeds/terminal_jet_elliptic_216T.txt", n_rand=8192,
    ))

    # 2. WORLD RECORD: Fused GF(2^12) dual-number jet = 99 T (vs 126 T Karatsuba => -27 T, -21.4%!)
    nu, nv, nw, t99 = load_gf2_terms(SEEDS / "gf12_jet_p1gf16_99T.txt")
    receipts.append(emit_and_verify_terms(
        "dual_jet_gf12_p1gf16_99T_zeroanc",
        "Fused GF(2^12) dual-number jet (s,a)x(u,w)->(s*u, s*w+a*u) via 11 rational pts of P^1(GF(16)); -27 T (-21.4%) vs 126-T Karatsuba",
        nu, nv, nw, t99,
        lambda z, y: fmul(z & 4095, y & 4095) | ((fmul(z & 4095, y >> 12) ^ fmul(z >> 12, y & 4095)) << 12),
        "seeds/gf12_jet_p1gf16_99T.txt", n_rand=8192,
    ))

    # 3. WORLD RECORD: GF(2^24) Frobenius Pair (Z*n, Z^2*n) (= JA[0]) = 177 T (-21 T vs 198-T, -9 T vs 186-T!)
    nu, nv, nw, t177 = load_gf2_terms(SEEDS / "gf24_Zn_Z2n_177T.txt")
    receipts.append(emit_and_verify_terms(
        "pair24_Zn_Z2n_177T_zeroanc",
        "GF(2^24) Frobenius pair (Z*n, Z^2*n) (= JA[0]) via P^1(GF(16)) (11 shared pair4_12T + 5 single mul16_9T); -21 T vs 198-T & -9 T vs 186-T JA",
        nu, nv, nw, t177,
        lambda Z, n: kmul(Z, n) | (kmul(ksq(Z), n) << 24),
        "seeds/gf24_Zn_Z2n_177T.txt", n_rand=8192,
    ))

    # 4. WORLD RECORD: GF(2^24) Conjugation Pair (X*n, X*conj(n)) = 154 T (77.0 T/mul, -44 T vs 198-T!)
    nu, nv, nw, t154 = load_gf2_terms(OUT / "best_gf24_conj_R154.txt")
    receipts.append(emit_and_verify_terms(
        "pair24_Xn_Xconj_154T_zeroanc",
        "GF(2^24) K/F-conjugation pair (X*n, X*n^4096) = (X*n, X*conj(n)); 77.00 T per GF(2^24) mul, -44 T (-22.2%) vs 198-T!",
        nu, nv, nw, t154,
        lambda X, n: kmul(X, n) | (kmul(X, kconj(n)) << 24),
        "best_gf24_conj_R154.txt", n_rand=8192,
    ))

    # 5. WORLD RECORD: Direct GF(2^12) 2x2 Outer Product (a*x, a*y, b*x, b*y) = 154 T (38.50 T/mul vs 42.00 T/mul!)
    # Invert output map of t154 directly on w:
    #   d0 = P00 ^ 2048*P11, d1 = P01 ^ P10 ^ P11, e0 = P00 ^ P01 ^ 2048*P11, e1 = P01 ^ P10
    #   => P01 = d0^e0, P11 = d1^e1, P10 = e1^P01 = d0^e0^e1, P00 = d0 ^ 2048*P11!
    t154_outer = []
    for u, v, w in t154:
        d0 = w & 4095; d1 = (w >> 12) & 4095; e0 = (w >> 24) & 4095; e1 = (w >> 36) & 4095
        p01 = d0 ^ e0
        p11 = d1 ^ e1
        p10 = e1 ^ p01
        p00 = d0 ^ fmul(2048, p11)
        w_out = p00 | (p01 << 12) | (p10 << 24) | (p11 << 36)
        t154_outer.append((u, v, w_out))
    # Also save term file for direct reuse
    with (OUT / "best_outer2x2_gf12_R154.txt").open("w") as f:
        f.write(f"24 24 48 {len(t154_outer)}\n")
        for u, v, w in t154_outer: f.write(f"{u:x} {v:x} {w:x}\n")
    receipts.append(emit_and_verify_terms(
        "outer2x2_gf12_154T_zeroanc",
        "GF(2^12) 2x2 outer product (a,b)x(x,y)->(a*x, a*y, b*x, b*y) in standard MOD=0x1053; 38.50 T/mul (beats 4*42=168T by -14T, ZERO ancillas!)",
        24, 24, 48, t154_outer,
        lambda ab, xy: fmul(ab & 4095, xy & 4095) | (fmul(ab & 4095, xy >> 12) << 12) | (fmul(ab >> 12, xy & 4095) << 24) | (fmul(ab >> 12, xy >> 12) << 36),
        "best_outer2x2_gf12_R154.txt", n_rand=8192,
    ))

    # 6. NEW WORLD RECORD: GF(2^12) (x*y, x*y^64) = 55 T (BEATS OUR OWN WAVE-1 56-T RECORD!!)
    nu, nv, nw, t55 = load_gf2_terms(SEEDS / "pair12_xy_xy64_55T.txt")
    receipts.append(emit_and_verify_terms(
        "pair12_xy_xy64_55T_zeroanc",
        "NEW WORLD RECORD GF(2^12) Frobenius pair (x*y, x*y^64) = 55 T via 5-pt GF(4^3) x outer2x2_gf4_11T (beats Wave-1 56T by -1T, -29T vs 84T; 13.75 T per GF(2^6) mul!)",
        nu, nv, nw, t55,
        lambda x, y: fmul(x, y) | (fmul(x, gf_pow(y, 64, 12, MOD12)) << 12),
        "seeds/pair12_xy_xy64_55T.txt", n_rand=8192,
    ))

    # 7. Clean-Room Kickmix-Verified GF(2^12) (x*y, x*y^2) = 67 T (-17 T vs 84-T)
    nu, nv, nw, t67 = load_gf2_terms(SEEDS / "xy_xy2_67T.txt")
    receipts.append(emit_and_verify_terms(
        "pair12_xy_xy2_67T_zeroanc",
        "GF(2^12) Frobenius pair (x*y, x*y^2) = 67 T via 9-pt GF(8)+jet + Bartoli-Zini-Zullo 7-term GF(8) pair (-17 T vs 84T, 0 ancillas)",
        nu, nv, nw, t67,
        lambda x, y: fmul(x, y) | (fmul(x, fsq(y)) << 12),
        "seeds/xy_xy2_67T.txt", n_rand=8192,
    ))

    # 8. Universal Leaf Breakthrough: GF(4) 2x2 Outer Product = 11 T (2.75 T/mul vs 3.00 T/mul!)
    nu, nv, nw, t11 = load_gf2_terms(OUT / "best_outer2x2_gf4_R11.txt")
    receipts.append(emit_and_verify_terms(
        "outer2x2_gf4_11T_zeroanc",
        "Universal GF(4) 2x2 outer-product leaf (a,b)x(x,y)->(a*x,a*y,b*x,b*y) = 11 T (2.75 T/mul vs 3.00 T/mul); lifts to 55T GF(2^6), 154T GF(2^12), 363T GF(2^24)!",
        nu, nv, nw, t11,
        lambda ab, xy: M4[ab & 3][xy & 3] | (M4[ab & 3][xy >> 2] << 2) | (M4[ab >> 2][xy & 3] << 4) | (M4[ab >> 2][xy >> 2] << 6),
        "best_outer2x2_gf4_R11.txt", exhaustive_all_inputs=True,
    ))

    (OUT / "wave2_receipts.json").write_text(json.dumps(receipts, indent=2) + "\n")
    print(f"\n=== ALL {len(receipts)} WAVE-2 KICKMIX PRIMITIVES EMITTED & VERIFIED (0 ERRORS) -> wave2_receipts.json ===", flush=True)

if __name__ == "__main__":
    main()
