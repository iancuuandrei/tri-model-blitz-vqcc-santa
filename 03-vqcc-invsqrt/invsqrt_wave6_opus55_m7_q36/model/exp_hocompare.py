# compare HO cost: delta/d C = 2^27[(1+v)^-1/2 - 1] + 2^26 v  vs continued-root C = 2^27(u^2 - u^3 + ...)
# both as functions of the 19 DIV2 pattern bits (P_mid = 2^18 - 1/2 - pat); count addend bits after quantising the
# Walsh coefficients, for a given worst-case table error (exact over all 2^19 patterns)
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('\\', 1)[0])
import howalsh as H
pat = np.arange(1 << 19, dtype=np.int64)
P = H.P_of_pat(pat)
Cdd = H.C_ideal(P)                                   # delta/d (P = -2^25 v)
u = -P / 2.0 ** 26
Ccr = 2.0 ** 27 * (1.0 / (1.0 + u) - 1.0) + 2.0 ** 27 * u   # continued root: N = 2^27/(1+u), N_reg = 2P + C
for name, T in (('delta/d', Cdd), ('cont.root', Ccr)):
    c0, w = H.chi_coeffs(T)
    order = np.argsort(-np.abs(w))
    print(f'{name}: C range [{T.min():.0f},{T.max():.0f}]', flush=True)
    for fq in (0, 1, 2):
        q = 2 ** fq
        for thr_bits in (4, 3, 2, 1, 0, -1, -2):
            thr = 2.0 ** thr_bits
            sel = np.abs(w) >= thr
            wq = np.round(w * q) / q
            wq[~sel] = 0
            approx = c0 + (wq[None, :] if False else 0)
            # evaluate table error exactly via inverse Walsh of the kept quantised coefficients
            Wh = np.zeros_like(w); Wh[sel] = -wq[sel] / 2.0
            # T_approx = c0' + sum_S w_S chi_S ; use fast Walsh: T = sum_S Wh_S (-1)^{S.pat} + const
            Ta = Wh.copy()
            h = 1; n = len(Ta)
            while h < n:
                Ta = Ta.reshape(-1, 2, h); a = Ta[:, 0, :] + Ta[:, 1, :]; b = Ta[:, 0, :] - Ta[:, 1, :]
                Ta = np.stack([a, b], axis=1).reshape(n); h *= 2
            Ta = Ta + (c0 + np.sum(wq[sel]) / 2.0)
            err = np.floor(Ta) - T
            off = -(err.max() + err.min()) / 2
            half = (err.max() - err.min()) / 2
            nb = int(sum(bin(int(round(abs(v) * q))).count('1') for v in wq[sel]))
            if thr_bits in (2, 0, -2) or True:
                pass
            print(f'   fq {fq} thr 2^{thr_bits}: terms {int(sel.sum())} addend bits {nb}  table half-range err {half:.2f}', flush=True)
