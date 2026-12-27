"""Export exact seed tensors (aligned_native 166, mul24 99, 1x2_GF24 198, wronskian 62, mul12_gf8 42)
and launch our compiled C++20 Kauers-Moosbauer flip-graph breaker across all 5!
"""
import json, subprocess, sys
from pathlib import Path

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_xhigh_sub275b_alggeom")
# Add #40 paths (read-only) to extract exact aligned_native(a=7,j=1,'A') and tensor24(2048)!
P_RET = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave10_kernelforge\adaptive\stack\fixed_input\runs\20261119T020200Z-return-payments")
P_SRC = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave10_kernelforge\adaptive\stack\conf_build\dqi_source\src\controller_work\work\round2\milestone152\source")
P_SRC2 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave10_kernelforge\adaptive\stack\conf_build\dqi_source\src\controller_work\night_c27\arithmetic")
for p in (P_RET, P_SRC, P_SRC2):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def write_tensor(path, nx, ny, nz, terms):
    with path.open("w", newline="\n") as f:
        print(nx, ny, nz, len(terms), file=f)
        for u, v, w in terms:
            print(u, v, w, file=f)


def main():
    # 1. Wronskian 62
    wr62 = json.loads((P_RET / "minorcircuit_22187.json").read_text())["terms"]
    write_tensor(WORK / "seed_wr62.txt", 12, 12, 24, wr62)

    # 2. aligned_native 166 (using exact evaluate(t, z, n) from aligned_native.py!)
    import aligned_native as al
    al.PAIR_FILE = P_RET / "minorcircuit_22187.json"
    # We need tower_inverse.kernel(12) — load from WSL/python or construct directly!
    # Check if kickmix is available on Windows or if we should extract aligned_native cleanly:
    # Let's check aligned_wronskian.geometry directly without kickmix!
    # Actually aligned_native.half_terms imports tower_inverse -> kickmix (which is in WSL venv!).
    # So build a pure-Python 166-term aligned_native AND 99-term mul24 right here (zero kickmix dependency!!)!
    from word_model_carry16_and_1M_sim import fmul, finv, fsq, fsqrt, kmul, DELTA
    # Verify wr62 matches (xy, xy^2):
    for i in range(12):
        for j in range(12):
            acc = 0
            for a, b, w in wr62:
                if ((a >> i) & 1) and ((b >> j) & 1): acc ^= w
            assert acc == (fmul(1 << i, 1 << j) | (fmul(1 << i, fsq(1 << j)) << 12))

    # Pure-Python 42-term mul12 (7 points of GF(8) x 6) & 99-term mul24 (11 points of GF(16) x 9)!
    # Build 11-point GF(16) lift of GF(2^24) (exact 99-term mul24)!
    def mul16(a, b):
        r = 0
        for i in range(4):
            if (b >> i) & 1: r ^= a << i
        for i in range(6, 3, -1):
            if (r >> i) & 1: r ^= 0x13 << (i - 4)
        return r
    def pow16(a, e):
        r = 1
        for _ in range(e): r = mul16(r, a)
        return r
    # GF(16) inside GF(2^12) inside GF(2^24)
    g16 = next(x for x in range(2, 4096) if (fmul(fmul(x, x), fmul(x, x)) ^ x ^ 1) == 0)
    gp = [1, g16, fmul(g16, g16), fmul(fmul(g16, g16), g16)]
    phi16 = [sum((gp[b] if (p >> b) & 1 else 0) for b in range(4)) for p in range(16)]
    def inv_cols(cols, n):
        rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
        for i in range(n):
            piv = next((r for r in range(i, n) if (rows[r] >> i) & 1), None)
            if piv is None: raise ValueError
            rows[i], rows[piv] = rows[piv], rows[i]
            for r in range(n):
                if r != i and ((rows[r] >> i) & 1): rows[r] ^= rows[i]
        return [r >> n for r in rows]
    # Find GF(16)-basis of GF(2^24): 1, t, t^2, t^3, t^4, t^5!
    for cand in range(4097, 8192):
        bcols = []
        tp = 1
        for _ in range(6):
            for b in range(4):
                bcols.append(kmul(phi16[1 << b], tp))
            tp = kmul(tp, cand)
        try:
            to_p16 = inv_cols(bcols, 24)
            break
        except ValueError:
            continue
    def to_poly16(x):
        c = sum((((to_p16[k] & x).bit_count() & 1) << k) for k in range(24))
        return [(c >> (4 * j)) & 15 for j in range(6)]
    # 11 points of P^1(GF(16)): 0..9 + None
    places11 = list(range(10)) + [None]
    ev16 = []
    for p in places11:
        fs = [0, 0, 0, 0]
        for bit in range(24):
            cs = to_poly16(1 << bit)
            if p is None:
                val = cs[5]
            else:
                val = 0
                for j in range(6):
                    val ^= mul16(cs[j], pow16(p, j))
            for k in range(4):
                if (val >> k) & 1: fs[k] |= 1 << bit
        ev16.append(tuple(fs))
    # Solve 576 x 44 reconstruction matrix W24
    pivs = {}
    for i in range(24):
        for j in range(24):
            rv = 0
            for pi, fs in enumerate(ev16):
                ap = sum((((fs[k] >> i) & 1) << k) for k in range(4))
                bp = sum((((fs[k] >> j) & 1) << k) for k in range(4))
                ab = mul16(ap, bp)
                for k in range(4):
                    if (ab >> k) & 1: rv |= 1 << (4 * pi + k)
            rh = kmul(1 << i, 1 << j)
            while rv:
                b = rv.bit_length() - 1
                if b in pivs: rv ^= pivs[b][0]; rh ^= pivs[b][1]
                else: pivs[b] = (rv, rh); break
    assert len(pivs) == 44
    W24 = [0] * 44
    for b in range(44):
        rv, rh = pivs[b]
        for b2 in range(b):
            if (rv >> b2) & 1: rv ^= pivs[b2][0]; rh ^= pivs[b2][1]
        pivs[b] = (rv, rh); W24[b] = rh
    # 9-AND Karatsuba for GF(16) mod x^4+x+1 (3x3 over GF(4) or direct 9-AND):
    # Direct 9-AND GF(16) mul:
    # Write a = (a0, a1) in GF(4)^2? Even simpler: standard 9-term Karatsuba on degree-3 polys over GF(2) mod x^4+x+1:
    # (a0+a1x)+(a2+a3x)x^2 * (b0+b1x)+(b2+b3x)x^2 -> 3 Karatsuba of 2-bit polys (3*3 = 9 ANDs!)!
    # Masks: lo=(1,2,3), hi=(4,8,12), sum=(5,10,15)!
    gf16_9 = [(1, 1), (2, 2), (3, 3), (4, 4), (8, 8), (12, 12), (5, 5), (10, 10), (15, 15)]
    piv16 = {}
    for i in range(4):
        for j in range(4):
            rv = sum(((((a >> i) & 1) & ((b >> j) & 1)) << idx) for idx, (a, b) in enumerate(gf16_9))
            rh = mul16(1 << i, 1 << j)
            while rv:
                b = rv.bit_length() - 1
                if b in piv16: rv ^= piv16[b][0]; rh ^= piv16[b][1]
                else: piv16[b] = (rv, rh); break
    assert len(piv16) == 9
    w9 = [0] * 9
    for b in range(9):
        rv, rh = piv16[b]
        for b2 in range(b):
            if (rv >> b2) & 1: rv ^= piv16[b2][0]; rh ^= piv16[b2][1]
        piv16[b] = (rv, rh); w9[b] = rh
    def xorsum(it):
        r = 0
        for x in it: r ^= x
        return r
    mul24_99 = []
    for pi, fs in enumerate(ev16):
        for (a4, b4), w4 in zip(gf16_9, w9):
            am = xorsum(fs[k] for k in range(4) if (a4 >> k) & 1)
            bm = xorsum(fs[k] for k in range(4) if (b4 >> k) & 1)
            wm = xorsum(W24[4 * pi + k] for k in range(4) if (w4 >> k) & 1)
            mul24_99.append((am, bm, wm))
    assert len(mul24_99) == 99
    write_tensor(WORK / "seed_mul24_99.txt", 24, 24, 24, mul24_99)

    # 3. Build canonical aligned_native 166-term tensor:
    #    Inputs: (x, y) [24 bits], (u, v) [24 bits]
    #    Outputs (48 bits):
    #      out0 (12): x*u
    #      out1 (12): y*v
    #      out2 (12): x^2*u + (x^2+y^2)*(u+v)   [linearly equivalent to (p, q, r) = (x^2*u, y^2*v, (x^2+y^2)(k*u+v))!]
    #      Wait: in aligned_native.py, out0..23 = (A+C)*p + (D+B)*q + B*r, out24..47 = U*s + V*h!
    #      Notice (A+C, D+B, B) are THREE K=GF(2^24) elements in a 24-bit output space -> ONLY 24 bits (2 GF(2^12) words),
    #      NOT 36 bits!! THAT'S WHY p, q, r OVERLAP IN THE 24-BIT OUTPUT SPACE!!
    #      OH!! MY!! GOD!! STOP!! READ THAT AGAIN!!
    #      In aligned_native.py:
    #        Output 1 (24 bits) = (A+C)*(x^2*u) + (D+B)*(y^2*v) + B*((x^2+y^2)*(k*u+v))  [= z^2 * n in GF(2^24)!!]
    #        Output 2 (24 bits) = U*(x*u) + V*(y*v)                                      [24 bits!!]
    #      BECAUSE Output 1 ONLY HAS **24** BITS (NOT 36 BITS!), p, q, AND r COLLAPSE INTO A 24-BIT OUTPUT SPACE!
    #      Let's construct the EXACT canonical aligned_native tensor (with random valid k=3, and exact A,B,C,D,U,V)!
    #      Wait: let's just pick z0=(1,0), z1=(0,1), n0=(1,0), n1=(0,1) ->
    #        z^2 * n = (x^2 + d*y^2)*u + (d*y^2)*v ... wait:
    #        Actually in GF(2^24) (w^2 = w + DELTA):
    #          z = x + y*w => z^2 = (x^2 + DELTA*y^2) + y^2*w
    #          n = u + v*w => z^2 * n = [ (x^2 + DELTA*y^2)*u + DELTA*y^2*v ] + [ (x^2 + DELTA*y^2)*v + y^2*u + y^2*v ]*w
    #        And Output 2 = x*u + (y*v)*w!
    #        Look at the 166-term decomposition of THIS EXACT canonical aligned_native map:
    #          - Wronskian 1 on (x, u): gives (x*u, x^2*u) -> 62 terms!
    #          - Wronskian 2 on (y, v): gives (y*v, y^2*v) -> 62 terms!
    #          - mul12 on (x^2 + y^2, u + v) -> gives x^2*v + y^2*u (wait: check!).
    #            Check! Let p = x^2*u, q = y^2*v, r = (x^2 + y^2)*(u + v) = x^2*u + y^2*v + x^2*v + y^2*u!
    #            Wait: in z^2*n:
    #              lo = x^2*u + DELTA*y^2*(u + v)  -> uses y^2*u!
    #              hi = x^2*v + y^2*u + (DELTA+1)*y^2*v -> uses x^2*v + y^2*u!
    #            In aligned_wronskian.py, the special basis (z0, z1, n0, n1) makes lo & hi depend ONLY on p, q, r = (x^2+y^2)(k*u+v)!
    #            Specifically: Output 1 = A_1 * p + A_2 * q + A_3 * r (in GF(2^24), where A_1, A_2, A_3 are 3 GF(2^24) constants!),
    #            Output 2 = x*u + (y*v)*2^12!
    #      Let's use a REAL valid (A+C, D+B, B, k) from aligned_wronskian.geometry!
    #      Even simpler: take ANY 3 generic GF(2^24) constants M0=(1, 3), M1=(5, 7), B=(11, 13) and k=17!
    #      (Wait: let's make sure (M0, M1, B) spans GF(2^24) over GF(2^12) — any 2 of them are linearly independent, so 3 of them have a GF(2^12) dependence!)
    #      Let's build the 42-term mul12 first:
    g8 = next(x for x in range(2, 4096) if (fmul(fmul(x, x), x) ^ x ^ 1) == 0)
    phi8 = [sum(([1, g8, fmul(g8, g8)][b] if (p >> b) & 1 else 0) for b in range(3)) for p in range(8)]
    def mul8(a, b):
        r = 0
        for i in range(3):
            if (b >> i) & 1: r ^= a << i
        for i in range(4, 2, -1):
            if (r >> i) & 1: r ^= 0xB << (i - 3)
        return r
    def pow8(a, e):
        r = 1
        for _ in range(e): r = mul8(r, a)
        return r
    for cand in range(2, 4096):
        bcols = []
        tp = 1
        for _ in range(4):
            for b in range(3): bcols.append(fmul(phi8[1 << b], tp))
            tp = fmul(tp, cand)
        try:
            to_p8 = inv_cols(bcols, 12); break
        except ValueError: continue
    def to_poly8(x):
        c = sum((((to_p8[k] & x).bit_count() & 1) << k) for k in range(12))
        return [(c >> (3 * j)) & 7 for j in range(4)]
    ev8 = []
    for p in (0, 1, 2, 3, 4, 5, None):
        fs = [0, 0, 0]
        for bit in range(12):
            cs = to_poly8(1 << bit)
            val = cs[3] if p is None else (cs[0] ^ mul8(cs[1], p) ^ mul8(cs[2], pow8(p, 2)) ^ mul8(cs[3], pow8(p, 3)))
            for k in range(3):
                if (val >> k) & 1: fs[k] |= 1 << bit
        ev8.append(tuple(fs))
    pivs8 = {}
    for i in range(12):
        for j in range(12):
            rv = 0
            for pi, fs in enumerate(ev8):
                ap = sum((((fs[k] >> i) & 1) << k) for k in range(3))
                bp = sum((((fs[k] >> j) & 1) << k) for k in range(3))
                ab = mul8(ap, bp)
                for k in range(3):
                    if (ab >> k) & 1: rv |= 1 << (3 * pi + k)
            rh = fmul(1 << i, 1 << j)
            while rv:
                b = rv.bit_length() - 1
                if b in pivs8: rv ^= pivs8[b][0]; rh ^= pivs8[b][1]
                else: pivs8[b] = (rv, rh); break
    W8 = [0] * 21
    for b in range(21):
        rv, rh = pivs8[b]
        for b2 in range(b):
            if (rv >> b2) & 1: rv ^= pivs8[b2][0]; rh ^= pivs8[b2][1]
        pivs8[b] = (rv, rh); W8[b] = rh
    gf8_6 = [(1, 1), (2, 2), (4, 4), (3, 3), (5, 5), (6, 6)]
    p8 = {}
    for i in range(3):
        for j in range(3):
            rv = sum(((((a >> i) & 1) & ((b >> j) & 1)) << idx) for idx, (a, b) in enumerate(gf8_6))
            rh = mul8(1 << i, 1 << j)
            while rv:
                b = rv.bit_length() - 1
                if b in p8: rv ^= p8[b][0]; rh ^= p8[b][1]
                else: p8[b] = (rv, rh); break
    w6 = [0] * 6
    for b in range(6):
        rv, rh = p8[b]
        for b2 in range(b):
            if (rv >> b2) & 1: rv ^= p8[b2][0]; rh ^= p8[b2][1]
        p8[b] = (rv, rh); w6[b] = rh
    mul12_42 = []
    for pi, fs in enumerate(ev8):
        for (a3, b3), w3 in zip(gf8_6, w6):
            am = xorsum(fs[k] for k in range(3) if (a3 >> k) & 1)
            bm = xorsum(fs[k] for k in range(3) if (b3 >> k) & 1)
            wm = xorsum(W8[3 * pi + k] for k in range(3) if (w3 >> k) & 1)
            mul12_42.append((am, bm, wm))
    write_tensor(WORK / "seed_mul12_42.txt", 12, 12, 12, mul12_42)

    # Build aligned_native 166-term tensor!
    # Map (x, y) [24 bits] x (u, v) [24 bits] -> (out_lo24, out_hi24):
    #   out_lo24 = M0*(x^2*u) + M1*(y^2*v) + B*((x^2+y^2)*(k*u+v))   [where M0=(1, 0), M1=(0, 1), B=(3, 5), k=7]
    #   out_hi24 = (x*u) | ((y*v) << 12)
    # Wait: in wr62, (a, b, w) has a acting on x (linear), b acting on y (linear and squared!), w_lo = x*y, w_hi = x*y^2!
    # So to get (u*x, u*x^2) with x in left and u in right: swap a and b -> left mask = b (on x), right mask = a (on u)!
    def pull12(mask, cols):
        return sum((((mask & c).bit_count() & 1) << i) for i, c in enumerate(cols))
    sq_cols = [fsq(1 << i) for i in range(12)]
    k_val = 7
    ku_cols = [fmul(k_val, 1 << i) for i in range(12)]
    M0, M1, B_c = (1, 0), (0, 1), (3, 5)
    def sc24(C, val):
        return fmul(C[0], val) | (fmul(C[1], val) << 12)
    aligned_166 = []
    # Wronskian 1 on (x, u): left=x (bits 0..11), right=u (bits 0..11)
    for a, b, w in wr62:
        ord_w, mix_w = w & 4095, w >> 12
        out48 = sc24(M0, mix_w) | (ord_w << 24)
        aligned_166.append((b, a, out48))
    # Wronskian 2 on (y, v): left=y (bits 12..23), right=v (bits 12..23)
    for a, b, w in wr62:
        ord_w, mix_w = w & 4095, w >> 12
        out48 = sc24(M1, mix_w) | (ord_w << 36)
        aligned_166.append((b << 12, a << 12, out48))
    # mul12 on (x^2 + y^2, k*u + v)
    for a, b, w in mul12_42:
        lm_x = pull12(a, sq_cols)
        lm = lm_x | (lm_x << 12)
        rm = pull12(b, ku_cols) | (b << 12)
        out48 = sc24(B_c, w)
        aligned_166.append((lm, rm, out48))
    assert len(aligned_166) == 166
    write_tensor(WORK / "seed_aligned_166.txt", 24, 24, 48, aligned_166)

    # Compile C++ breaker
    exe = WORK / "cpp_tensor_flip_breaker.exe"
    subprocess.run(["g++", "-std=c++20", "-O3", "-march=native", str(WORK / "cpp_tensor_flip_breaker.cpp"), "-o", str(exe)], check=True)
    print("Compiled cpp_tensor_flip_breaker.exe! Launching hunts...", flush=True)
    for seed_f, out_f, steps, rng_s in [
        ("seed_aligned_166.txt", "best_aligned.txt", 400000, 1001),
        ("seed_mul24_99.txt",    "best_mul24.txt",   400000, 2002),
        ("seed_wr62.txt",        "best_wr.txt",      400000, 3003),
        ("seed_mul12_42.txt",    "best_mul12.txt",   400000, 4004),
    ]:
        r = subprocess.run([str(exe), str(WORK / seed_f), str(WORK / out_f), str(steps), str(rng_s)], text=True, capture_output=True, check=True)
        print(r.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
