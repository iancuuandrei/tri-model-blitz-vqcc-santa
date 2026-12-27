import zipfile, random

# 1. Inspect held_mask_timing.py and held_phase_splice.py (S3 fwalk divisions = 25,862 T!)
src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    for fn in ['held_mask_timing.py', 'reciprocal_scalar_handoffs.py']:
        matches = [n for n in z.namelist() if n.endswith(fn)]
        for m in matches[:1]:
            print(f"\n{'='*65}\nFILE: {m}\n{'='*65}")
            print(z.read(m).decode('utf-8', 'replace')[:4000])

# 2. Push GF(2^24) Wronskian below 172 using 17 places x (WRON16_12 + MUL16_9 + Frobenius conjugates!)
def mul12(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & 0x1000: a ^= 0x1053
    return r
def kmul(a, b):
    a0, a1 = a & 4095, a >> 12; b0, b1 = b & 4095, b >> 12
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(2048, bb)) | ((mul12(a0 ^ a1, b0 ^ b1) ^ aa) << 12)
def ksq(a): return kmul(a, a)
def dot(a, b): return (a & b).bit_count() & 1
def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 0x13 << (i - 4)
    return r
def inv_gf2_cols(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
    for i in range(n):
        piv = next(r for r in range(i, n) if (rows[r] >> i) & 1)
        rows[i], rows[piv] = rows[piv], rows[i]
        for r in range(n):
            if r != i and ((rows[r] >> i) & 1): rows[r] ^= rows[i]
    inv_rows = [r >> n for r in rows]
    return [sum(((inv_rows[i] >> j) & 1) << i for i in range(n)) for j in range(n)]

WRON16_12 = [
    (13, 10, 111), (4, 3, 237), (5, 15, 178), (2, 4, 53),
    (11, 14, 220), (3, 12, 137), (10, 8, 116), (12, 13, 41),
    (9, 5, 163), (14, 9, 66), (6, 6, 88), (1, 2, 35)
]
# Also build 9-term GF(16) mul
w4 = next(x for x in range(2, 16) if (mul16(x, x) ^ x ^ 1) == 0)
emb4 = [0, 1, w4, w4 ^ 1]
dec4 = {emb4[x0] ^ mul16(emb4[x1], 2): (x0, x1) for x0 in range(4) for x1 in range(4)}
def pull4(m2, s):
    return sum((dot(m2, dec4[1<<b][0] if s==0 else (dec4[1<<b][1] if s==1 else dec4[1<<b][0]^dec4[1<<b][1])) << b) for b in range(4))
MUL16_9_UV = [(pull4(a, s), pull4(b, s)) for s in range(3) for a, b in [(1,1),(2,2),(3,3)]]

g16 = next(x for x in range(2, 4096) if (mul12(mul12(x, x), mul12(x, x)) ^ x ^ 1) == 0)
gp16 = [1, g16, mul12(g16, g16), mul12(mul12(g16, g16), g16)]
phi16 = [0]*16
for p in range(16):
    for b in range(4):
        if (p >> b) & 1: phi16[p] ^= gp16[b]

# Try MULTIPLE irreducible degree-6 polynomials m_6(t) (different t_gen!) AND combined pool (WRON16_12 + single MUL16_9)!
# Wait: for a given t_gen, adding 17*12 + 17*9 = 357 forms (on x^2*y AND x*y!) gives HUGE nullity!
# Also note: scaling x -> a*x, y -> b*y inside WRON16_12 gives valid GF(16) Wronskian forms (a*x*b*y, a^2*x^2*b*y)!
rhs_576 = [kmul(1<<i, 1<<j) | (kmul(ksq(1<<i), 1<<j) << 24) for i in range(24) for j in range(24)]

def test_tgen(t_gen, ntrials=150):
    tp = [1]
    for _ in range(5): tp.append(kmul(tp[-1], t_gen))
    basis_cols = [kmul(phi16[1 << i], tp[j]) for j in range(6) for i in range(4)]
    try: coord_of = inv_gf2_cols(basis_cols, 24)
    except StopIteration: return 999, None
    def eval_p16(packed24, p, sq=False):
        cs = [(packed24 >> (4*j)) & 15 for j in range(6)]
        if p == 16: v = cs[5]
        else:
            v = 0
            for c in reversed(cs): v = mul16(v, p) ^ c
        return mul16(v, v) if sq else v
    def pull24(mask4, p, sq=False):
        return sum((dot(mask4, eval_p16(coord_of[i], p, sq)) << i) for i in range(24))
    # Pool: 17 places x 12 WRON16_12 + 17 places x 9 single(sq=True) + 17 places x 9 single(sq=False)
    uv = []
    for p in range(17):
        for u, v, _ in WRON16_12: uv.append((pull24(u, p, False), pull24(v, p, False)))
    for p in range(17):
        for u, v in MUL16_9_UV: uv.append((pull24(u, p, True), pull24(v, p, False)))
    for p in range(17):
        for u, v in MUL16_9_UV: uv.append((pull24(u, p, False), pull24(v, p, False)))
    uv = list(dict.fromkeys(uv))
    # Build pivoted system (only keep independent equations!)
    piv = {}
    for i in range(24):
        for j in range(24):
            rv = 0
            for k, (u, v) in enumerate(uv):
                if ((u>>i)&1) and ((v>>j)&1): rv |= (1 << k)
            rh = rhs_576[24*i + j]
            while rv:
                b = rv.bit_length() - 1
                if b in piv: rv ^= piv[b][0]; rh ^= piv[b][1]
                else: piv[b] = (rv, rh); break
            else:
                assert rh == 0
    eqs = list(piv.values())
    print(f"t_gen={hex(t_gen)}: pool={len(uv)}, rank={len(eqs)}, nullity={len(uv)-len(eqs)}")
    rng = random.Random(1000 + t_gen)
    best_n = 999; best_t = None
    # Bias orderings: put 11 common WRON + 5 single first, or random shuffles, or iterative support-pruning!
    for tr in range(ntrials):
        if tr == 0:
            order = list(range(len(uv)))
        elif tr < 20:
            # Prefer WRON16_12 (0..203) in front, then single(sq=True)
            w_idx = list(range(204)); rng.shuffle(w_idx)
            s_idx = list(range(204, len(uv))); rng.shuffle(s_idx)
            order = w_idx + s_idx
        elif best_t is not None and tr % 2 == 1:
            # Local search: put current active support LAST (so free vars are outside support, try dropping active vars!)
            act = [k for k in range(len(uv)) if best_sol[k]]
            inact = [k for k in range(len(uv)) if not best_sol[k]]
            rng.shuffle(act); rng.shuffle(inact)
            # Move 10..30 inactive vars to the front to kick out active vars!
            kick = rng.randint(5, 40)
            order = inact[:kick] + act + inact[kick:]
        else:
            order = list(range(len(uv))); rng.shuffle(order)
        inv_ord = [0] * len(order)
        for pos, orig in enumerate(order): inv_ord[orig] = pos
        p2 = {}
        for rv, rh in eqs:
            nrv = 0; x = rv
            while x:
                lsb = x & -x; nrv |= (1 << inv_ord[lsb.bit_length() - 1]); x ^= lsb
            while nrv:
                b = nrv.bit_length() - 1
                if b in p2: nrv ^= p2[b][0]; rh ^= p2[b][1]
                else: p2[b] = (nrv, rh); break
            else: assert rh == 0
        sol_ord = [0] * len(order)
        for b in sorted(p2.keys()):
            nrv, rh = p2[b]
            for b2 in range(b):
                if (nrv >> b2) & 1: rh ^= sol_ord[b2]
            sol_ord[b] = rh
        sol = [0] * len(order)
        for pos, orig in enumerate(order): sol[orig] = sol_ord[pos]
        nnz = sum(1 for w in sol if w)
        if nnz < best_n:
            best_n = nnz; best_sol = sol
            best_t = [(u, v, w) for (u, v), w in zip(uv, sol) if w]
            print(f"  t_gen={hex(t_gen)} tr={tr}: [NEW BEST!] rank={best_n}")
    return best_n, best_t

best_overall = 999; best_terms = None
for tg in [0x1001, 0x1002, 0x1003]:
    n, t = test_tgen(tg, 40)
    if n < best_overall: best_overall, best_terms = n, t

# Verify 576/576
for i in range(24):
    for j in range(24):
        g = 0
        for u, v, w in best_terms:
            if ((u>>i)&1) and ((v>>j)&1): g ^= w
        assert g == rhs_576[24*i + j]
print(f"\n>>> [VERIFIED 576/576!!] BEST GF(2^24) WRONSKIAN = {best_overall} (vs #47's 186 = -{186-best_overall} T/call!!)")
with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\gf24_wron_best.txt", "w") as f:
    f.write(f"{best_overall}\n")
    for u, v, w in best_terms: f.write(f"{u} {v} {w}\n")
