"""Analyze SpinFreeData_V1 cost model across (R, B, C, beta, J) to map the theoretical optimum."""
import sys
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers")
from dfthcsos.verify import heuristic_costs

def est_total(R, B, C, beta, J, lam_qroam=1):
    N = 76
    A = N + R * B
    K = (75 + J - 1) // J
    n_sel = (A - 1).bit_length()
    hc = heuristic_costs(N, R, B, C, beta)
    # Approximate ANGLE_k Toffolis (both passes):
    if lam_qroam == 1:
        t_ang_per = max(0, A - 2)
        ang_temp = max(0, n_sel - 1)
    else:
        # clean_2swap rough estimate with active width ~ 0.85 * J * beta
        w_eff = int(0.85 * J * beta)
        M = (A + lam_qroam - 1) // lam_qroam
        t_ang_per = max(0, M - 2) + 2 * (lam_qroam - 1) * w_eff + int(2 * (A ** 0.5))
        ang_temp = (lam_qroam - 1) * w_eff + max(0, n_sel - (lam_qroam.bit_length() - 1) - 1)
    q_ang = n_sel + J * beta + ang_temp
    t_ang = 2 * K * t_ang_per
    t_tot = t_ang + hc["toffoli"]
    q_tot = hc["persistent_qubits"] + J * beta + max(hc["temporary_qubits"], ang_temp)
    return dict(R=R, B=B, C=C, A=A, RC=R*C, beta=beta, J=J, lam=lam_qroam,
                q_ang=q_ang, t_ang=t_ang, t_heur=hc["toffoli"],
                t_in=hc["inner_state_prep_toffoli"], t_out=hc["outer_state_prep_toffoli"],
                t_giv=hc["givens_rotations_toffoli"],
                t_tot=t_tot, q_pers=hc["persistent_qubits"]+J*beta,
                q_htemp=hc["temporary_qubits"], q_tot=q_tot, TQ=t_tot*q_tot)

configs = [
    (65, 60, 60, 12, 8, 1),   # Official baseline
    (65, 60, 60, 11, 9, 1),
    (65, 60, 60, 10, 10, 1),
    (40, 50, 40, 11, 9, 1),
    (30, 50, 30, 11, 9, 1),
    (25, 48, 25, 11, 9, 1),
    (20, 48, 20, 11, 9, 1),
    (16, 48, 24, 11, 9, 1),
    (15, 57, 19, 11, 9, 1),
    (12, 60, 32, 11, 9, 1),
    (8, 64, 48, 11, 9, 1),
    (4, 128, 100, 11, 9, 1),
    (2, 200, 200, 11, 9, 1),
    (1, 350, 350, 11, 9, 1),
    (1, 300, 250, 11, 9, 1),
    (1, 250, 250, 10, 10, 1),
    (1, 200, 200, 10, 10, 1),
    (10, 32, 32, 10, 10, 1),
    (16, 32, 20, 10, 10, 1),
    (20, 32, 16, 10, 10, 1),
    (25, 32, 15, 10, 10, 1),
    (32, 32, 12, 10, 10, 1),
    (12, 48, 24, 10, 10, 1),
    (8, 48, 36, 10, 10, 1),
    (6, 64, 48, 10, 10, 1),
    (4, 96, 72, 10, 10, 1),
]

print(f"{'R':>3} {'B':>3} {'C':>3} {'A':>5} {'RC':>4} {'b':>2} {'J':>2} | {'T_ang':>7} {'T_in':>6} {'T_giv':>5} {'T_tot':>7} | {'Q_p':>4} {'Q_ht':>4} {'Q_tot':>5} | {'T*Q':>11} {'vs_base':>7}")
base_tq = est_total(65, 60, 60, 12, 8, 1)["TQ"]
for cfg in configs:
    try:
        r = est_total(*cfg)
        print(f"{r['R']:3d} {r['B']:3d} {r['C']:3d} {r['A']:5d} {r['RC']:4d} {r['beta']:2d} {r['J']:2d} | "
              f"{r['t_ang']:7d} {r['t_in']:6d} {r['t_giv']:5d} {r['t_tot']:7d} | "
              f"{r['q_pers']:4d} {r['q_htemp']:4d} {r['q_tot']:5d} | {r['TQ']:11,d} {base_tq/r['TQ']:6.2f}x")
    except Exception as e:
        print(f"{cfg}: ERROR {e}")
