"""bisect_end_v5_bug.py — 3-second bisect to find the exact step in stage_end_v5.py touching q9 and q22!"""
import json, os, sys
import kickmix as km
import numpy as np
sys.path.insert(0, "/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/jakedamico-vqcc/docs/invsqrt/tools")
import imodel
from km_core import KMCompiler
from stage_bm import FIELD, Q_Y3, Q_Y4, Q_Y5, Y_SIGN_QS_6_27, _get_main_nets
from stage_end import Q_C1, Q_C2, Q_C4, Q_C8, Q_TMP, Y25_QS, _apply_gated_clf_erase_hmr, _apply_gated_clf_xor, _get_k_classifiers, _resolve_end_wires
from stage_end_v5 import Q_TMP2
from stage_nrc import Q_S3, Q_V7
from synth_bool import emit_bool_net_erase_low_anc, emit_bool_net_low_anc
from compare_q35_champions import MAX_X, norm_root_m
from verify_ho_c18_h4_3m import eval_2zone_ho_h4

rng = np.random.default_rng(2031)
xs = np.concatenate([np.arange(1, 256, dtype=np.int64), rng.integers(256, MAX_X + 1, size=256, dtype=np.int64)])
n_shots = len(xs)
k, n, Q, d, delta = norm_root_m(xs, m=7)
v7 = Q - 128; s3 = np.minimum(k, 7)
f8 = ((k == 8) | (k == 9)).astype(np.int64); f9 = ((k == 9) | (k == 10)).astype(np.int64)
s1, _ = imodel.div1(Q, delta, rows=17)
D2 = (1 - s1[1]) << 17
for j in range(2, 18): D2 = D2 + (s1[j] << (18 - j))
D2 = imodel._wrap(D2 + (s1[18] ^ f8), 18)
z2, _ = imodel.div2(Q, D2, rows=18); _, P19 = imodel.quotient(z2)
raw_N, _, _, _, _ = eval_2zone_ho_h4(P19, off=0, za_shift=2)
N20 = imodel._wrap(raw_N ^ f9, 20)
y_m, V_rem = imodel.main_div(Q, N20, tail=7, top=18)

st = np.zeros((36, n_shots), dtype=np.bool_)
st[Q_Y3] = y_m[3]; st[Q_Y4] = y_m[4]; st[Q_Y5] = y_m[5]
for j in range(6, 28): st[Y_SIGN_QS_6_27[j]] = y_m[j]
st[FIELD[0]] = V_rem & 1; st[FIELD[1]] = (V_rem >> 1) & 1
for i in range(5): st[Q_V7[i]] = (v7 >> i) & 1
for i in range(3): st[Q_S3[i]] = (s3 >> i) & 1

k_clfs = _get_k_classifiers(); m_nets = _get_main_nets()
net_c8, n_c8 = k_clfs["c8_end"]; in_c8 = _resolve_end_wires(n_c8)
net_k9, n_k9 = k_clfs["k9_given_c8"]; in_k9 = _resolve_end_wires(n_k9)
net_k10, n_k10 = k_clfs["k10_given_c8"]; in_k10 = _resolve_end_wires(n_k10)
net_rv4, n_rv4 = m_nets["ret_v4"]; in_rv4 = _resolve_end_wires(n_rv4)
net_rv3, n_rv3 = m_nets["ret_v3"]; in_rv3 = _resolve_end_wires(n_rv3)
dirty_all = [Q_V7[0], Q_V7[1], FIELD[0], FIELD[1]] + list(Y25_QS[12:])

print("in_c8 =", list(zip(n_c8, in_c8)))
print("in_rv4 =", list(zip(n_rv4, in_rv4)))
print("in_rv3 =", list(zip(n_rv3, in_rv3)))

# Test ONLY Step 1 + Step 7 (ret_v4 + ret_v3 + c8_end fwd/undo):
for tag, do_c8, do_k910 in [("rv4+rv3 only", False, False), ("rv4+rv3+c8", True, False), ("rv4+rv3+c8+k910", True, True)]:
    comp = KMCompiler(36)
    emit_bool_net_erase_low_anc(comp, net_rv4, in_rv4, Q_C8, [Q_TMP], dirty_all + [Q_TMP2])
    emit_bool_net_erase_low_anc(comp, net_rv3, in_rv3, Q_TMP2, [Q_C8, Q_TMP], dirty_all)
    if do_c8:
        _apply_gated_clf_xor(comp, net_c8, in_c8, Q_C8, [Q_TMP, Q_TMP2], dirty_all, dst_is_zero=True)
    if do_k910:
        comp.cx(Q_C8, Q_C4)
        emit_bool_net_low_anc(comp, net_k9, in_k9, Q_TMP, [Q_TMP2], dirty_all, dst_is_zero=True)
        comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C1); comp.x(Q_TMP)
        emit_bool_net_erase_low_anc(comp, net_k9, in_k9, Q_TMP, [Q_TMP2], dirty_all)
        emit_bool_net_low_anc(comp, net_k10, in_k10, Q_TMP, [Q_TMP2], dirty_all, dst_is_zero=True)
        comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C2); comp.x(Q_TMP)
        emit_bool_net_erase_low_anc(comp, net_k10, in_k10, Q_TMP, [Q_TMP2], dirty_all)
        # undo k910
        emit_bool_net_low_anc(comp, net_k10, in_k10, Q_TMP, [Q_TMP2], dirty_all, dst_is_zero=True)
        comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C2); comp.x(Q_TMP)
        emit_bool_net_erase_low_anc(comp, net_k10, in_k10, Q_TMP, [Q_TMP2], dirty_all)
        emit_bool_net_low_anc(comp, net_k9, in_k9, Q_TMP, [Q_TMP2], dirty_all, dst_is_zero=True)
        comp.x(Q_TMP); comp.ccx(Q_C8, Q_TMP, Q_C1); comp.x(Q_TMP)
        emit_bool_net_erase_low_anc(comp, net_k9, in_k9, Q_TMP, [Q_TMP2], dirty_all)
        comp.cx(Q_C8, Q_C4)
    if do_c8:
        _apply_gated_clf_erase_hmr(comp, net_c8, in_c8, Q_C8, [Q_TMP, Q_TMP2], dirty_all)
    emit_bool_net_low_anc(comp, net_rv3, in_rv3, Q_TMP2, [Q_C8, Q_TMP], dirty_all, dst_is_zero=True)
    emit_bool_net_low_anc(comp, net_rv4, in_rv4, Q_C8, [Q_TMP], dirty_all + [Q_TMP2], dst_is_zero=True)
    circ = comp.finish()
    sim = km.Simulator(batch_size=n_shots, counting_operations=True, seed=7)
    sim.write_across_shots(comp.qs, st); sim.do(circ)
    out = np.asarray(sim.read_across_shots(comp.qs), dtype=np.bool_)
    bad = [(q, int(np.count_nonzero(out[q] != st[q]))) for q in range(36) if np.any(out[q] != st[q])]
    tof = sim.operation_statistics().num_toffoli_like / n_shots
    print(f"  [{tag:18s}]: Tof={tof:6.2f}, bad={bad}", flush=True)
