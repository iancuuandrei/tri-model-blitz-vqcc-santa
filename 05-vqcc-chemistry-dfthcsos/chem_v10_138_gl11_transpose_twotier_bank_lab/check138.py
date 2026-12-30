# SPDX-License-Identifier: Apache-2.0
import os
os.environ['LAB138_CAP']='54000000'
from lab138 import *
sys.path.insert(0,str(C))
import guard131
os.environ.update(TEMP=str(W),TMP=str(W))
from verify131 import verify_single_kmb,verify_full_family_64shot,prove_symbolic,decode_kmb,serialize_ops,km,official
from gl11_shears import synthesize_affine_ops
import algebra as alg
def mutations(raw,x,y,mode='strict'):
    nq,ops=decode_kmb(raw)
    assert nq<=128 and serialize_ops(ops)==raw
    prove_symbolic(ops,nq,x,y,mode)
    def reject(ops2,want=y):
        try:prove_symbolic(ops2,nq,x,want,mode)
        except (AssertionError,ValueError,IndexError):return True
        return False
    rejected=[]
    for op in [('X',0),('X',11),('CX',11,12),('Z_POW',0,.5),('HMR',11,0),('X',nq-1),('Z',0,0)]:
        assert reject(ops+[op]);rejected.append(str(op))
    for tag in ('CCX','HMR','CZ','CCZ'):
        hits=[i for i,p in enumerate(ops) if p[0]==tag]
        if hits:
            assert any(reject(ops[:i]+ops[i+1:]) for i in hits[:10])
            rejected.append('delete '+tag)
    bad=y.copy();bad[-1,-1]^=1
    assert reject(ops,bad)
    return rejected+['last reference bit']
def family(folder,q,mode='strict'):
    prev=np.zeros((len(q),5),'u1')
    mut=[]
    for j,y in enumerate(np.split(q,15,1)):
        f=folder/f'angle_k_{j}.kmb'
        mut.append(mutations(f.read_bytes(),prev,y,mode))
        prev=y
    v=verify_full_family_64shot(folder,q,salt_prefix='V10-138',repeats=8)
    v.update(mutations=mut,peak_bytes=peak())
    save(folder/'family.json',v)
    print(folder.name,'passed',v['observed_mean_one_way_pass'],v['max_qubits'],peak(),flush=True)
if __name__=='__main__':
    dest=W/'baseline134'
    dest.mkdir(exist_ok=True)
    for i in range(15):
        p=f'angle_k_{i}.kmb'
        (dest/p).write_bytes((inputs[11].parents[2]/'release'/p).read_bytes())
    family(dest,np.load(inputs[11])['angle_words'],'trajectory')
