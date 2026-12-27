# SPDX-License-Identifier: Apache-2.0
"""15-second test: check a4 (|E|=14, scaffold=36, term_new=1) with Exact Belady on k=1!"""
import numpy as np
import compiler_38 as c38

aw = np.load(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave10_depth3_fullxor\replay_B\guarded.npz")["angle_words"].astype(np.int64)
for k in [0, 1]:
    _, _, D35, a30 = c38.extract_38_delta(aw, k)
    pairs = c38.solve_38_paired_writes(D35[:, a30], d_target_list=(18,), seed=42 + 17 * k)
    pi = [(s, y, z, c38._v_to_int(F), c38._v_to_int(G)) for s, y, z, F, G in pairs]
    # Add a4 into cfg_table temporarily via wrapper
    c38._compile_38_single(aw, k, pi, seed=42, anc_cfg="a3", pref_bump=0)
    c38._compile_38_single(aw, k, pi, seed=42, anc_cfg="o42", pref_bump=0)
