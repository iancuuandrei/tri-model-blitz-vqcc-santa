import sys, tempfile
from pathlib import Path
import numpy as np

STRIKE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon_fullxor_cotrain")
sys.path.insert(0, str(STRIKE))
import fullxor_compiler as fxc
import cotrain_femoco_sota as cs

for name, R, B, C, sched, T_heur, Q_tot, lam in [
    ("H69_8_127_54_sota", 8, 127, 54, "taper_sota", 6658, 404, 46.865),
    ("H77_9_127_45_sota", 9, 127, 45, "taper_sota", 6422, 405, 46.862),
    ("H77_9_127_45_h150", 9, 127, 45, "taper_h77_150", 6422, 405, 46.862),
]:
    rng = np.random.default_rng(2026)
    A = 76 + R * B
    J, brot = 5, 7
    words = (rng.integers(-32, 32, size=(A, 75), dtype=np.int64)) % 128
    addr = np.arange(A)
    lo, hi = addr & 15, addr >> 4
    levels = cs.get_relation_levels(sched, J=J)
    # Plant exact separable relations matching `levels` (each mask constrains XOR of bits in `mm` between k and k-1)
    for bit, bmasks in levels:
        for k in sorted(bmasks):
            for mm in bmasks[k]:
                # Pick highest set slot in mm as dependent bit
                slots = [sl for sl in range(J) if (mm >> sl) & 1]
                dep = slots[-1]
                g = rng.integers(0, 2, size=16, dtype=np.int64)
                h = rng.integers(0, 2, size=int(hi.max()) + 1, dtype=np.int64)
                want = g[lo] ^ h[hi]
                cur_par = np.zeros(A, dtype=np.int64)
                for sl in slots:
                    cur_par ^= ((words[:, (k - 1) * J + sl] >> bit) & 1)
                    if sl != dep:
                        cur_par ^= ((words[:, k * J + sl] >> bit) & 1)
                new_b = cur_par ^ want
                words[:, k * J + dep] = (words[:, k * J + dep] & ~(1 << bit)) | (new_b << bit)
    # Enforce exact signed gauge bit6 == bit5
    b5 = (words >> 5) & 1
    words = (words & ~(1 << 6)) | (b5 << 6)

    with tempfile.TemporaryDirectory() as td:
        res = fxc.compile_family_fullxor(
            words, Path(td), J=J, brot=brot, tries=6, use_parity=True, use_kills=True, try_c4=False, write_kmb=False, seed=42, verbose=False
        )
        ccx = res["total_ccx_per_pass"]
        T_tot = T_heur + 2 * ccx
        score = lam * T_tot * Q_tot
        c4s = sum(1 for r in res["loaders"] if r["used_c4"])
        rs = [r["indep_outputs"] for r in res["loaders"]]
        ccxs = [r["ccx"] for r in res["loaders"]]
        print(
            f"[{name}] CCX/pass={ccx} (max_Q={res['max_qubits']}, c4={c4s}/15) -> T_tot={T_tot}, Q={Q_tot} "
            f"-> Score={score:,.1f} | r={rs} | ccx={ccxs}",
            flush=True,
        )
