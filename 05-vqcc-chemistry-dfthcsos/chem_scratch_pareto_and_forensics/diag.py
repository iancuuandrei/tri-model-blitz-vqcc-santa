import math, numpy as np, sys
sys.path.insert(0, r"C:\Users\Andrei\.t3\scratch\2026-12-25-am-foarte-mult-usage-ramas-f88c3170")
from quant_az_sweep import sim_az_stnrd_int, REL_TOL

for k, w_R, w_D, p_sh, L, b_s in [(6, 20, 17, 2, 19, 10), (7, 18, 16, 2, 18, 8), (7, 19, 16, 2, 19, 8), (8, 17, 15, 2, 17, 7)]:
    drop = w_R - w_D
    sh_init = w_R + k - 22
    n = 1 << k
    r_bits = 21 - k
    worst = 0.0
    worst_info = ""
    fails = 0
    for s in range(2 * n):
        high, j = divmod(s, n)
        m_mid = 1.0 + (j + 0.5) / n
        h = 0.5 / n
        scale = math.sqrt(2.0) if high else 1.0
        val_d = scale * (m_mid ** 1.5) / (1.0 + 3.0 * h * h / (64.0 * m_mid * m_mid))
        chosen = None
        for b_try in (0, 1):
            d0_f = math.ldexp(val_d, w_R - 1 - b_try)
            d0_qv = d0_f / float(1 << drop)
            c0_qv = d0_qv * 0.75 / m_mid / n / 4.0
            cv = max(0, round(c0_qv))
            sp = sum((2 * cv + (1 << i)) >> (i + 1) for i in range(b_s))
            ct = round(d0_qv)
            if ct - sp >= (1 << (w_D - 1)) and ct + sp < (1 << w_D):
                chosen = (b_try, d0_f, d0_qv, c0_qv, cv, sp, ct)
                break
        if chosen is None:
            print(f"STRADDLE k={k} s={s} h={high} j={j} val_d={val_d:.5f}")
            fails += 1
            continue
        band, d0_full, d0_q, c0_q, c, span, center = chosen
        K_seg = k + 1 + band
        t_arr = np.arange(0, 1 << r_bits, max(2, (1 << r_bits)//64), dtype=np.int64)
        z = (1 << 21) + (j << r_bits) + t_arr
        y_exact = 1.0 / np.sqrt(z / float(1 << (20 if high else 21)))
        eps_y = y_exact * REL_TOL
        coeff = [(2 * c + (1 << i)) >> (i + 1) for i in range(b_s)]
        change = sum((((t_arr >> (r_bits - 1 - i)) & 1) * 2 - 1) * a for i, a in enumerate(coeff))
        d_q = center + change
        d_al = (d_q << drop) | (1 if p_sh > 0 else 0)
        initial = (t_arr - (1 << (r_bits - 1))) << sh_init
        ovf = np.max(np.abs(2 * initial) - d_al)
        if ovf >= -2:
            if fails < 3:
                print(f"OVF k={k} s={s} h={high} j={j} band={band} ovf={ovf} max2i={np.max(np.abs(2*initial))} minD={d_al.min()}")
            fails += 1
            continue
        digits = sim_az_stnrd_int(initial, d_q, w_D, w_R, p_sh, L)
        q_val = (digits + 0.5) * (2.0 ** -(K_seg + L))
        rhs = y_exact - q_val
        base_f = round(0.5 * (rhs.min() + rhs.max()) * (1 << 26)) * (2.0 ** -26)
        r_max = float(np.max(np.abs(rhs - base_f) / eps_y))
        if r_max > worst:
            worst = r_max
            worst_info = f"s={s}(h={high},j={j},b={band},K={K_seg},d0q={center},c={c})"
    print(f"SUMMARY k={k} wR={w_R} wD={w_D} p={p_sh} L={L}: fails={fails}, worst={worst:.4f}x at {worst_info}")
