"""Exact heuristic cost model (official SpinFreeData_V1) + loader-cost scenarios for shape screening."""
import sys, math, json
sys.path.insert(0, '/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers')
from dfthcsos.verify import heuristic_costs

N = 76

def costs(R, B, C, brot=7, J=5, ccx_pass=None, ang_temp=None):
    h = heuristic_costs(N, R, B, C, brot)
    A = N + R * B
    sel = (A - 1).bit_length()
    out = dict(R=R, B=B, C=C, K=R*C, A=A, sel=sel, h_T=h['toffoli'], h_persist=h['persistent_qubits'],
               h_temp=h['temporary_qubits'], outer_T=h['outer_state_prep_toffoli'], inner_T=h['inner_state_prep_toffoli'],
               giv_T=h['givens_rotations_toffoli'])
    if ccx_pass is not None:
        T = 2 * ccx_pass + h['toffoli']
        temp = max(h['temporary_qubits'], ang_temp if ang_temp is not None else 0)
        Q = h['persistent_qubits'] + J * brot + temp
        out.update(T=T, Q=Q, TQ=T * Q)
    return out

if __name__ == '__main__':
    ref = costs(9, 127, 45, ccx_pass=3220, ang_temp=82)
    print(json.dumps(ref))
    ref2 = costs(9, 127, 45, ccx_pass=3415, ang_temp=82)
    print(json.dumps(ref2))
