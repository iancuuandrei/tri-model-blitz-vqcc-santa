import math, numpy as np, sys
sys.path.insert(0, r"C:\Users\Andrei\.t3\scratch\2026-12-25-am-foarte-mult-usage-ramas-f88c3170")
from quant_az_sweep import sim_az_stnrd_int, REL_TOL

# Check intrinsic error of sim_az_stnrd_int on random (N, D) first!
rng = np.random.default_rng(1)
for w_R, w_D, p_sh, L in [(18, 16, 2, 18), (19, 16, 2, 19), (19, 16, 3, 19), (18, 16, 3, 18), (18, 16, 0, 17), (19, 17, 0, 18)]:
    drop = w_R - w_D
    Dq = rng.integers(1 << (w_D - 1), 1 << w_D, size=4096, dtype=np.int64)
    Dodd = (Dq << drop) | (1 if p_sh > 0 else 0)
    N = np.array([rng.integers(-(d // 2) + 8, d // 2 - 8) for d in Dodd], dtype=np.int64)
    dig = sim_az_stnrd_int(N, Dq, w_D, w_R, p_sh, L)
    # Exact formula: (N - 0.5)/Dodd = 0.5*(1 - 2^-L) - dig / 2^L  => dig / 2^L + 0.5/2^L = 0.5 - (N - 0.5)/Dodd
    q_got = (dig + 0.5) / float(1 << L)
    q_exp = 0.5 - (N - (0.5 if p_sh > 0 else 0.0)) / Dodd
    err = np.max(np.abs(q_got - q_exp))
    print(f"AZ-STNRD intrinsic wR={w_R} wD={w_D} p={p_sh} L={L}: max_err={err:.3e} ({err / 2.0**-(L+1):.2f} x 2^-{L+1})")

# Now inspect s=8 error decomposition (Pade error vs D-quant error vs div error)!
k, w_R, w_D, p_sh, L, b_s = 7, 19, 16, 2, 19, 8
drop = w_R - w_D; sh_init = w_R + k - 22; n = 1 << k; r_bits = 21 - k
high, j = 0, 8
m_mid = 1.0 + (j + 0.5) / n; h = 0.5 / n
val_d = (m_mid ** 1.5) / (1.0 + 3.0 * h * h / (64.0 * m_mid * m_mid))
K_seg = k + 1
d0_full = math.ldexp(val_d, w_R - 1); d0_q = d0_full / (1 << drop); c0_q = d0_q * 0.75 / m_mid / n / 4.0
t_arr = np.arange(0, 1 << r_bits, 2, dtype=np.int64)
z = (1 << 21) + (j << r_bits) + t_arr
y_exact = 1.0 / np.sqrt(z / float(1 << 21))
eps_y = y_exact * REL_TOL
c = round(c0_q); coeff = [(2*c+(1<<i))>>(i+1) for i in range(b_s)]
change = sum((((t_arr>>(r_bits-1-i))&1)*2-1)*a for i,a in enumerate(coeff))
center = round(d0_q); d_q = center + change; d_al = (d_q << drop) | 1
initial = (t_arr - (1 << (r_bits - 1))) << sh_init

# 1. Exact continuous Pade with exact d0_full, c0_full
y_cont = 1.0/math.sqrt(m_mid) - (initial / (d0_full * (1.0 + 0.75/(m_mid) * (t_arr - (1<<(r_bits-1))) * 2**-21))) * 2**-K_seg
print(f"\ns=8 Pade continuous err:   {np.max(np.abs(y_cont - y_exact)/eps_y):.4f}x")
# 2. Exact division with quantized d_al
q_exdiv = (0.5 - (initial - 0.5) / d_al) * 2**-K_seg
rhs_ex = y_exact - q_exdiv
print(f"s=8 Exact-div quant-D err: {np.max(np.abs(rhs_ex - 0.5*(rhs_ex.min()+rhs_ex.max()))/eps_y):.4f}x")
# 3. AZ-STNRD division
dig = sim_az_stnrd_int(initial, d_q, w_D, w_R, p_sh, L)
q_az = (dig + 0.5) * 2**-(K_seg + L)
rhs_az = y_exact - q_az
print(f"s=8 AZ-STNRD full err:     {np.max(np.abs(rhs_az - 0.5*(rhs_az.min()+rhs_az.max()))/eps_y):.4f}x")
# Check where error peaks!
err_vec = (rhs_ex - 0.5*(rhs_ex.min()+rhs_ex.max())) / eps_y
print(f"s=8 Exact-div err at [0, mid, end]: {err_vec[0]:+.3f}x, {err_vec[len(err_vec)//2]:+.3f}x, {err_vec[-1]:+.3f}x")
