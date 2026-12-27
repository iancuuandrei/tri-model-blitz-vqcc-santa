# SPDX-License-Identifier: Apache-2.0
"""Ablation Kickmix unit test for Wave 3 Endnode strikes:
  (0) Wave2_Endnode baseline
  (1) + Strike W3-3: endnode_fused_sg_ui (-35 T)
  (2) + Strike W3-4a: R_F4 HMR s -> ci59 + else branch
  (3) + Strike W3-4b: R_F1 compact_inverse_twelve_59 (-2 T)
"""
import os, sys, shutil
from pathlib import Path
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2")
import build_qv2_neon_wave2_q889 as W2B

WORK = Path("/tmp/dqi_neon_test_endnode")
if WORK.exists():
    shutil.rmtree(WORK)
V7, CE, inst, _scope, CODE, _vh = W2B.setup_wave2_environment(WORK)
from quantum_reciprocal import bit_matrix
ef = CODE / "endnode.py"
base_src = ef.read_text()

rng = np.random.default_rng(330001)
shots = 1024
h_vals = rng.integers(0, 1 << 24, (33, shots), dtype=np.int64)
s_vals = rng.integers(0, 1 << 12, (5, shots), dtype=np.int64)
s_vals[4] = rng.integers(1, 4096, shots, dtype=np.int64)
# Inject edge cases:
# [0:64]: heads=0, S66=0 (forces nA=0 -> s=1!)
h_vals[:, :64] = 0; s_vals[0, :64] = 0
# [64:128]: S68=0, S69=0 (forces n2=0 or c0/C/h edge cases)
s_vals[2:4, 64:128] = 0
# [128:192]: heads=0, S66..S69=0 (singular!)
h_vals[:, 128:192] = 0; s_vals[:4, 128:192] = 0
# [192:256]: S66=0 only (random heads)
s_vals[0, 192:256] = 0
p_vals = rng.integers(0, 2, (865 - 33 * 24 - 60, shots), dtype=bool)
ins = np.concatenate([*(bit_matrix(h_vals[i], 24) for i in range(33)),
                      *(bit_matrix(s_vals[i], 12) for i in range(5)), p_vals])

def patch_w3_3(src):
    old1 = """        from norm_division import divide
        divide(b, (d0, d1), sg)
        for w, mq in ((d0, R['mq0']), (d1, R['mq1'])):
            b.cz(mq, w); b.free(mq)"""
    new1 = """        from norm_division import divide
        _u_sg = ci22(b, sg)
        b.swap(sg, _u_sg)
        _mret_sg = hmr_word(b, _u_sg)
        _ret_d = [deferred_scale(b, w, sg) for w in (d0, d1)]
        import multi_qphase
        multi_qphase.emit(b, sg, list(zip((d0, d1), _ret_d)))
        for _m in _ret_d: b.free(_m)
        for w, mq in ((d0, R['mq0']), (d1, R['mq1'])):
            b.cz(mq, w); b.free(mq)"""
    assert src.count(old1) == 1
    src = src.replace(old1, new1)
    old2 = """        if b.num_allocated_qubits + 24 > 889:
            u = ci22(b, Ui)
            b.swap(Ui, u); Ui, u = u, Ui
            mret = hmr_word(b, Ui); pass"""
    new2 = """        if b.num_allocated_qubits + 24 > 889:
            u = Ui
            mret = _mret_sg; pass"""
    assert src.count(old2) == 1
    return src.replace(old2, new2)

def patch_w3_4a(src):
    old = """        # inverse of F4
        if b.num_allocated_qubits + 24 > 889:
            U = ci22(b, T)
            b.swap(T, U); T, U = U, T
            mret = hmr_word(b, T); pass
            ws = (a, bw, S68, S69)
            retained = [deferred_scale(b, w, U) for w in ws]
            import multi_qphase
            multi_qphase.emit(b, U, list(zip(ws, retained)), mret)
            for m in retained: b.free(m)
        else:
            U = ci22(b, T)
            for w in (a, bw, S68, S69):
                m = deferred_scale(b, w, U); repay(b, w, T, m)
            b.swap(T, U); T, U = U, T
            mT = hmr_word(b, T); pinv(b, U, mT); b.free(mT)
        previous=R.pop('original_F4_masks')
        for j,(w,m) in enumerate(zip((U,a,bw,S68,S69),previous)):
            if not (False and j==1):b.cz(w,m)
            b.free(m)
        nA, dA, eA = U, a, bw
        assert [tuple(x) for x in (nA, dA, eA)] == [tuple(x) for x in (g['nA'], g['dA'], g['eA'])]
        # inverse of F3
        b.cswap(s, nA, dA); zx(b, nA, s); free1(s)"""
    new = """        # inverse of F4 (Strike W3-4a)
        _ms_rf4 = hmr_word(b, km.array([s]))
        assert b.num_allocated_qubits + 24 <= 889, b.num_allocated_qubits
        from wave2_kernels import compact_inverse_twelve_59 as _ci59_rf4
        U = _ci59_rf4(b, T)
        for w in (a, bw, S68, S69):
            m = deferred_scale(b, w, U); repay(b, w, T, m)
        b.swap(T, U); T, U = U, T
        mT = hmr_word(b, T); pinv(b, U, mT); b.free(mT)
        previous=R.pop('original_F4_masks')
        for j,(w,m) in enumerate(zip((U,a,bw,S68,S69),previous)):
            if not (False and j==1):b.cz(w,m)
            b.free(m)
        nA, dA, eA = U, a, bw
        assert [tuple(x) for x in (nA, dA, eA)] == [tuple(x) for x in (g['nA'], g['dA'], g['eA'])]
        s = one(b); zx(b, dA, s); b.cz(_ms_rf4[0], s); b.free(_ms_rf4)
        # inverse of F3
        b.cswap(s, nA, dA); zx(b, nA, s); free1(s)"""
    assert src.count(old) == 1
    return src.replace(old, new)

def patch_w3_4b(src):
    old = """        else:
            Li = ci22(b, lam)"""
    new = """        else:
            from wave2_kernels import compact_inverse_twelve_59 as _ci59
            Li = _ci59(b, lam)"""
    assert src.count(old) == 1
    return src.replace(old, new)

for label, src in [
    ("0_Wave2_base", base_src),
    ("1_plus_W3_3_fused_sg_ui", patch_w3_3(base_src)),
    ("2_plus_W3_4b_ci59_rf1", patch_w3_4b(patch_w3_3(base_src))),
    ("3_plus_W3_4a_rf4_hmr_s", patch_w3_4a(patch_w3_4b(patch_w3_3(base_src)))),
]:
    ef.write_text(src)
    sys.modules.pop("endnode", None)
    import endnode as EN
    b = km.CircuitBuilder(); b.set_max_qubits(889)
    heads = [b.create_quantum_register(24, f'H{i}') for i in range(33)]
    S66, S67, S68, S69, lam = [b.create_quantum_register(12, k) for k in ('S66', 'S67', 'S68', 'S69', 'lam')]
    pad = b.create_quantum_register(865 - 33 * 24 - 60, 'pad')
    seq = EN.SeqEnd(CE.SLOT_NODE, V7.P.Tail)
    N, D, R = seq.forward(b, heads, S66, S67, S68, S69, lam)
    seq.reverse(b, heads, N, D, R)
    c = b.finish_circuit()
    sig = km.array([*(q for h in heads for q in h), *S66, *S67, *S68, *S69, *lam, *pad])
    anc = [km.q(i) for i in range(865, c.num_qubits)]
    sim = km.Simulator(batch_size=shots, seed=3, counting_operations=True)
    sim.use_same_registers_as(c); sim.write_across_shots(sig, ins); sim.do(c)
    ve_m = np.any(sim.read_across_shots(sig) ^ ins, axis=0)
    se_m = np.any(sim.read_across_shots(anc), axis=0)
    pe_m = sim.read_phase_flipped_across_shots()
    mt = sim.operation_statistics().num_toffoli_like / shots
    # Break down errors by slice!
    sl = [(nm, int(ve_m[a:b_].sum()), int(pe_m[a:b_].sum())) for nm, a, b_ in
          [("h0_s66=0", 0, 64), ("s68_69=0", 64, 128), ("all0", 128, 192), ("s66=0", 192, 256), ("rand", 256, 1024)]]
    print(f"[{label:24s}] Q={c.num_qubits} static={c.operation_statistics().num_toffoli_like:5d} mean={mt:8.2f} "
          f"ve={int(ve_m.sum()):3d} se={int(se_m.sum()):2d} pe={int(pe_m.sum()):3d} | {sl}", flush=True)

shutil.rmtree(WORK)
