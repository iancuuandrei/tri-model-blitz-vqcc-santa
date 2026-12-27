# SPDX-License-Identifier: Apache-2.0
import json, sys, numpy as np
from pathlib import Path
WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon61_allgreen_753092_sub255m")
sys.path.insert(0, str(WS))
from compiler61 import compile_batch_61

z = np.load(WS / "prepared61.npz", allow_pickle=False)
aw = np.asarray(z["angle_words"], dtype=np.int64)
meta = json.loads((WS / "prepared61_meta.json").read_text())
G_high = [int(x, 16) for x in meta["G_high_hex"]]
Z_fin = meta["Z_final"]

for k in [1, 5, 8, 0]:
    try:
        raw, st = compile_batch_61(aw, k, G_high, Z_fin[k], d_target_list=[18], seed=61, n_threads=8, lock_slack=21, verify=True)
        print(
            f"Batch {k:2d}: CCX={st['ccx']:3d} "
            f"(W={st['W']}, lo={st['lo']}, hi={st['hi']} [min={st['hi_min_exact']}, ovh={st['hi_ovh']:+d}, "
            f"anc={st['n_anc']}, ex185={st['n_extra_185']}, term={st['n_term']}]) "
            f"nq={st['nq']} hmr={st['hmr']} wc={st['word_controls']} mut={st['mutations_rejected']}/{st['mutations_total']} ({st['elapsed_s']}s)",
            flush=True,
        )
    except Exception as e:
        print(f"Batch {k:2d}: FAILED -> {e}", flush=True)
