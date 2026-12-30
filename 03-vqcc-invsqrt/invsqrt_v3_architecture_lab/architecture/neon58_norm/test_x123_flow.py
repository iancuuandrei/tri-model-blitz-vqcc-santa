"""Analyze x=1,2,3 under n = x << 18 (no SMALL_N in NORM) through ROOT, CENTRE, DIV1, FOLD_K."""
import sys
sys.path.insert(0, 'architecture/neon58_norm/fusion36')
sys.path.insert(0, 'architecture/neon58_norm/fusion36/vendor')
import numpy as np
import imodel as M
import exception as E
import folded as F
import idle as I
import router as R
import numeric as N
import invsqrt_fc_kit as K
import root as RT

# Simulate exact gate-level ROOT + CENTRE on n = x << 18 for x = 1, 2, 3 (and x = 4..15)
x = np.arange(1, 64, dtype=np.int64)
n = np.where(x <= 3, x << 18, x << (2 * np.where(x <= 15, 9, 8)))
c = K.Circ(22)
c.cap = 36
c.narrow = True
X = list(range(22))
c.tag("ROOT")
RT.st_root(c, X, 7)
c.tag("CENTRE")
RT.st_centre(c, X, 7)

sim = K.Sim(len(x), 36, seed=1)
sim.set_word(range(22), n)
sim.run(c.ops)
delta_gate = sim.get_word(range(15), signed=True)
v_gate = sim.get_word(range(15, 22), signed=False)
q_gate = v_gate + 128

print("x | n=x<<2k | q_gate | delta_gate | imodel_q | imodel_delta")
km, nm, qm, dm = M.norm_root(x)
for i in range(6):
    print(f"{x[i]:2d} | {n[i]:7d} | {q_gate[i]:6d} | {delta_gate[i]:10d} | {qm[i]:8d} | {dm[i]:12d}")

# Run DIV1 on (q_gate, delta_gate)
s, U = M.div1(q_gate, delta_gate)
D_raw = M.div2_dividend(s, np.zeros_like(x))
print("\nDIV1 output D_raw (18-bit signed) and v_gate for x=1..6:")
for i in range(6):
    print(f"x={x[i]}: v={v_gate[i]} (q={q_gate[i]}), D_raw={D_raw[i]} (u18={D_raw[i]&((1<<18)-1):#07x})")

# Compare with exception.targets_D() and SMALL_N
print("\nexception.targets_D():", E.targets_D())
print("exception.patches():", E.patches())
from norm_root import SMALL_N
_, _, q3, d3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
s3, _ = M.div1(q3, d3)
D3 = M.div2_dividend(s3, np.zeros(3, dtype=np.int64))
print("\nCurrent fusion36 SMALL_N pre-DIV2 (before CODE xor 1 for k=8):")
for j in range(3):
    print(f"x={j+1}: q={q3[j]}, D_raw={D3[j]}, D_in(xor 1)={D3[j]^1}")

# Check D_raw for x=1,2,3 from x<<18 vs targets_D!
t_ref, tol = N.reference(np.array([1, 2, 3], dtype=np.int64))
print("\nCheck what phase x=1,2,3 get if we just run DIV2->HO->MAIN on (q_gate, D_raw) WITHOUT patching!")
for i in range(3):
    for k_r in (8, 9):
        for code in range(4):
            D_try = D_raw[i] ^ code
            z, _ = M.div2(np.array([q_gate[i]]), np.array([D_try]))
            _, P = M.quotient(z)
            h = F.correction()
            u = 2 * P + h[(P >> 7) + 2048]
            if not (-524288 <= u[0] < 524288 and (u[0] ^ P[0]) >= 0):
                continue
            y, _ = I.adjusted(np.array([q_gate[i]]), u, np.array([k_r]))
            w = np.uint64(R.observable(y, np.array([k_r]))[0])
            w28 = w << np.uint64(28)
            diff = int((w28 - t_ref[i]).view(np.int64))
            oct_k = round(-diff / (1 << 61)) % 8
            rem = int((w28 + (np.uint64(oct_k) << np.uint64(61)) - t_ref[i]).view(np.int64))
            print(f"  x={i+1} k_r={k_r} code={code}: q={q_gate[i]} D={D_try} P={P[0]} u={u[0]} rem={rem} tol={tol[i]} oct={oct_k}")
