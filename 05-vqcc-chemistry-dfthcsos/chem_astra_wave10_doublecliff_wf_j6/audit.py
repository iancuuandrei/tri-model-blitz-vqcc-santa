# SPDX-License-Identifier: Apache-2.0
"""Only the official cost model, for 6 words and a 128-qubit loader."""
from raw import *
import json
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def audit():
    rows=[]
    for line in Path('official.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((OFF.parents[1]/f).read_bytes()).hexdigest()==h,f
    for R,B,C in [(7,135,58),(7,135,59),(7,134,58),(7,135,62),(7,144,61),(7,156,64),(6,158,68),(8,136,54),(9,127,45),(9,129,48),(9,132,48),(9,133,48),(9,135,48),(9,139,50),(9,143,48),(10,129,43)]:
        b=8 if B>128 else 7
        m=SpinFreeData_V1(R,B,C,76,10,b)
        q,t=m.inner_state_prep_qubit_cost(),m.outer_state_prep_qubit_cost()
        A=76+R*B
        Q=q['persistent']+t['persistent']+6*b+max(q['temporary'],t['temporary'],128-6*b-(A-1).bit_length())
        T=m.outer_state_prep()+m.inner_state_prep()+m.givens_rotations()
        row=dict(R=R,B=B,C=C,brot=b,A=A,sel=(A-1).bit_length(),k2=m.find_qroam_size_to_minimize_global_temp_ancilla((B-1).bit_length()+11),Q=int(Q),T_heur=int(T),ccx_cap_270M_at_lambda47=int((270e6/Q/47-T)//2),ccx_cap_354M_at_lambda47=int((354e6/Q/47-T)//2))
        print(row)
        rows.append(row)
    Path('shapes.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':audit()
