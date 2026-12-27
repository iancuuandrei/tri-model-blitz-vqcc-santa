# SPDX-License-Identifier: Apache-2.0
"""Small regression fixture for sparse KMB position mapping and upstream optimizers."""
import tempfile, shutil
import post as p
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(dir=root/'tmp') as tmp:
    f=Path(tmp)
    (f/'code').mkdir()
    for module in ('retain.py','rankmerge.py','andmerge.py'):
        shutil.copyfile(root/'fusion/code'/module,f/'code'/module)
    p.dump(f/'stages.json',[dict(stage='trial',entry=840,exit=840,peak=841)])
    ops=[0x06,0x12,0x31,0x40,0x31,0x41,0x12,0x31,0x31,0x31,0x31,0x31,0x31]
    streams=dict(qqq0=[0,0,15,15,20,20,20,20],qqq1=[1,1,16,16,21,22,23,24],
        qqq2=[2,3,17,18,30,30,30,30],q0=[840,840],b0=[0,0],bc=[],qq0=[],qq1=[])
    regs=[('S'+str(i),[(True,12*i+j) for j in range(12)]) for i in range(70)]
    p.K.write_kmb(f/'full.kmb',np.array(ops,np.uint8),streams,tags=[b'hybrid/trial'],registers=regs)
    p.optimize(f,0,8)
    d=f/'post_0_8'
    k=p.K.read(d/'dqi.kmb')
    assert k.counts['qqq']==3 and k.num_qubits==841
    assert k.stream('b0').tolist()[:2]==[0,1] and 0x41 in k.op_types
    del k
    p.ledger(d/'dqi.kmb',f,True)
    p.sweep(f,8)
    print('Sparse mapping, register gaps and retention sweep passed.')
