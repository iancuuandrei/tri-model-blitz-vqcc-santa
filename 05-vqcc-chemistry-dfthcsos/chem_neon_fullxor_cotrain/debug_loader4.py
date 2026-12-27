import sys, traceback
import numpy as np
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_fullxor_cotrain")
import fullxor_compiler as fxc

rng = np.random.default_rng(2026)
A = 76 + 8 * 127
J, brot = 5, 7
sw = rng.integers(-32, 32, size=(A, 75), dtype=np.int64)
words = sw % 128
addr = np.arange(A)
lo, hi = addr & 15, addr >> 4
plan_rels = {0: 0, 1: 5, 2: 5, 3: 9, 4: 9, 5: 9, 6: 9, 7: 9, 8: 12, 9: 12, 10: 12, 11: 12, 12: 15, 13: 15, 14: 15}
for k in range(1, 15):
    nrel = plan_rels[k]
    cnt = 0
    for bit in range(3):
        for sl in range(J):
            if cnt >= nrel:
                break
            g = rng.integers(0, 2, size=16, dtype=np.int64)
            h = rng.integers(0, 2, size=int(hi.max()) + 1, dtype=np.int64)
            want_d = g[lo] ^ h[hi]
            prev_bit = (words[:, (k - 1) * J + sl] >> bit) & 1
            new_bit = prev_bit ^ want_d
            words[:, k * J + sl] = (words[:, k * J + sl] & ~(1 << bit)) | (new_bit << bit)
            cnt += 1
    b5 = (words[:, k * J : (k + 1) * J] >> 5) & 1
    words[:, k * J : (k + 1) * J] = (words[:, k * J : (k + 1) * J] & ~(1 << 6)) | (b5 << 6)

for k in (3, 4, 8, 12):
    print(f"--- Testing loader {k} ---", flush=True)
    try:
        comp = fxc.compile_loader_fullxor(words, k, J=5, brot=7, tries=8, use_parity=True, use_kills=True, try_c4=True, seed=42)
        cur_b = words[:, k*J:(k+1)*J]
        prev_b = words[:, (k-1)*J:k*J] if k > 0 else np.zeros_like(cur_b)
        cert = fxc.certify_fullxor_kmx(comp.kmx_text, cur_b ^ prev_b, A=A, n_sel=11, J=5, brot=7)
        print(f"  OK k={k}: CCX={comp.toffoli_count} (cache={comp.cache_ccx}, out={comp.output_ccx}, c4={comp.used_c4}, grps={comp.group_sizes}, prods={comp.group_products})", flush=True)
    except Exception:
        traceback.print_exc()
