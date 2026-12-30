# SPDX-License-Identifier: Apache-2.0
"""In-memory deterministic reconstruction against the already verified bytes."""
from guard import *
import mixed,fastmix,tri,emit,kmb77
same={}
def compare(name,ops,k,A,stats):
    candidate=kmb77.encode_kmb(ops)
    assert candidate==(Path('artifacts')/(name+'.kmb')).read_bytes()
    receipt=json.loads((Path('artifacts')/(name+'.json')).read_text())
    assert sha(candidate)==receipt['sha256']
    same[name]=sha(candidate)
    print('byte-identical',name,flush=True)
if __name__=='__main__':
    mixed.check=fastmix.check=compare
    mixed.try_shear()
    fastmix.fixed()
    for A in [1473,1408]:
        o,s=emit.four(1,A)
        compare(f'groups47_B1_{A}',o,1,A,s)
        for l,m in ((1,2),(2,2),(1,3),(2,3)):
            o,s=tri.make(1,A,l,m,wide=True)
            compare(f'tri{l}{m}{11-l-m}_B1_{A}',o,1,A,s)
    o,s=tri.make(1,1473,2,3)
    compare('tri236_lift_B1_1473',o,1,1473,s)
    assert len(same)==13
    assert raw(1)==Path('artifacts/inherited_B1.kmb').read_bytes()
    save('replay.json',dict(verified_control=sha(raw(1)),regenerated=same))

