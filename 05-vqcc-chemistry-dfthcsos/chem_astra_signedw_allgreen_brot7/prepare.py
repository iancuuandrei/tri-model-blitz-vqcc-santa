# SPDX-License-Identifier: Apache-2.0
"""Only edit angle words whose parent is identically zero and keep HMR/XOR deltas simple."""
from raw import *
import json,hashlib
def prepare(src,out):
    data=dict(np.load(src+'.npz',allow_pickle=False))
    w=data['angle_words']
    assert np.all((w>=0)&(w<64))
    E=data['tree_edges'];org=w.copy()
    active=np.zeros((len(w),n),bool)
    active[:,0]=True
    dead=np.zeros_like(w,dtype=bool)
    for k,(p,r) in enumerate(E):
        dead[:,k]=~active[:,p]
        active[:,r]=active[:,p]&(w[:,k]%64!=0)
        active[:,p]&=w[:,k]%64!=32
        w[dead[:,k],k]=w[dead[:,k],k-5] if k>=5 else 0
    assert np.all((org==w)|dead)
    before=math.reconstruct_u_vectors(org/64.,E)
    after=math.reconstruct_u_vectors(w/64.,E)
    delta=float(np.max(abs(before-after)))
    assert delta<2.e-14
    data['U']=after[n:].reshape(data['U'].shape)
    def cost(q):
        y=q.copy();y[:,5:]^=q[:,:-5]
        return int(np.unpackbits(y.astype('uint8')).sum())
    rec=dict(zero_parent=int(dead.sum()),changed=int((w!=org).sum()),changed_live=int(((w!=org)&~dead).sum()),
            max_vector_change=delta,delta_ones_before=cost(org),delta_ones_after=cost(w))
    assert rec['delta_ones_after']<=rec['delta_ones_before']
    np.savez(out+'.npz',**data)
    rec['sha256']=hashlib.sha256(Path(out+'.npz').read_bytes()).hexdigest()
    Path(out+'-dead.json').write_text(json.dumps(rec,indent=2))
    print(rec,flush=True)
if __name__=='__main__':prepare(*sys.argv[1:])
