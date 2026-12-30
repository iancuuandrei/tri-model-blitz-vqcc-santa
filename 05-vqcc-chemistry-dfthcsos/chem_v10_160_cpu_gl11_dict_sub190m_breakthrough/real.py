# SPDX-License-Identifier: Apache-2.0
from loader import *
from dfthcsos.verify import resource_costs,score_from_metrics,passes_accuracy
from verify136 import _circuit_from_kmb_bytes
import types
def real(src):
    z=dict(np.load('chem/'+src+'.npz'));table=z['angle_words']
    tag='real_'+src
    parts=[];details=[];words=[];x=np.zeros((len(table),5),'u1')
    for j in range(15):
        y=table[:,5*j:5*j+5]
        raw,m,mode=compile_47_v10(x,y,mode='strict' if not j else 'planted',max_ccz=0,n_gl11=0,plans_filter=['8+7_closed'],n_subspaces=6)
        raw,d=check(tag+'_'+str(j),decode_kmb(raw)[1],x,y,m)
        parts.append(raw);words.append(y);details.append(d);x=y
    verify(tag,details,parts,words)
    cost=resource_costs(types.SimpleNamespace(w=z['W'],num_orbitals=76),[_circuit_from_kmb_bytes(r) for r in parts],7,2*sum(d['ccx'] for d in details))
    g.safe_dump_json(tag+'_resources.json',cost)
    print(tag,cost,cap())
if __name__=='__main__':real(sys.argv[1])


