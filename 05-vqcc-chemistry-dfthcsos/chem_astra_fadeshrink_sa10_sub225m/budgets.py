# SPDX-License-Identifier: Apache-2.0
"""Resource-only thresholds for the requested shapes. No chemical feasibility implied."""
import json,math
from pathlib import Path
from raw import OFF
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def shape(R,B,C,bro):
    # The heuristic workspace dominates even if the loader takes 128 qubits.
    A=R*B+76
    cost=SpinFreeData_V1(R,B,C,76,10,bro)
    outer,inner=cost.outer_state_prep_qubit_cost(),cost.inner_state_prep_qubit_cost()
    Q=outer['persistent']+inner['persistent']+5*bro+max(outer['temporary'],inner['temporary'],128-(A-1).bit_length()-5*bro)
    T=cost.outer_state_prep()+cost.inner_state_prep()+cost.givens_rotations()
    k2=cost.find_qroam_size_to_minimize_global_temp_ancilla(math.ceil(math.log2(B))+11)
    def ceiling(value):return math.ceil((value/(46.78617959252637*Q)-T)/2)-1
    return dict(shape=[R,B,C],brot=bro,A=A,selection=(A-1).bit_length(),banks=(A+15)//16,Q=int(Q),
                k2=k2,T_heur=int(T),ccx_ceiling_at_lambda_floor={str(v):ceiling(v) for v in (243995920,240000000,235000000,225000000,205000000)})
if __name__=='__main__':
    shapes=[(9,105,48),(8,118,54),(8,111,54),(7,127,62)]+[(15,63,c) for c in range(26,31)]
    shapes+=[(12,79,36),(10,94,43),(9,111,48)]+[(9,127,c) for c in range(45,49)]
    rows=[shape(*s,7) for s in shapes]+[shape(9,b,48,8) for b in (127,129,133,137)]+[shape(9,127,48,9)]
    Path('budgets.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(*rows,sep='\n')
