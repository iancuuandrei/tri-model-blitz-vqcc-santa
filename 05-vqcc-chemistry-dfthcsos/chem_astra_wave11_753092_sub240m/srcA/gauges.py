# SPDX-License-Identifier: Apache-2.0
"""Gauge orbit ablation. Every variant is resolved through the full tree."""
from census import *
from random import Random
def retarget(z,P):
    w=z['angle_words']; B=int(z.get('brot',7));J=B-2
    state=np.zeros((len(w),76),np.int64)
    t=w.copy()
    for i in reversed(range(75)):
        p,c=z['tree_edges'][i]
        u=(w[:,i]*(1-2*(state[:,p]^state[:,c])))%(1<<B)
        f=P[:,i%J]^(u>>(B-1))^((u>>(B-2))&1)
        t[:,i]=u^(f<<(B-1))
        state[:,p]^=f
    assert np.array_equal(t&1,w&1)
    return {**z,'angle_words':t}
def main(name):
    z=dict(np.load(name+'.npz'));B=int(z.get('brot',7));J=B-2
    orig=z['angle_words'];addr=np.arange(len(orig))
    rng=Random(7087);H=[rng.getrandbits(155)for i in range(J)]
    P={'quadratic':np.stack([(addr&m)==m for m in [3,5,6,9,10,12][:J]],axis=1),
       'cubic_and_quartic':np.stack([(addr&m)==m for m in [7,11,13,14,15,19][:J]],axis=1),
       'indicators':np.stack([(addr%16)==l for l in range(16-J,16)],axis=1),
       'dense_bank':np.array([[(v>>(int(i)//8))&1 for v in H] for i in addr]),
       'zero':np.zeros((len(orig),J),int)}
    init=decode(z);out={}
    for label,p in P.items():
        t=retarget(z,p.astype(np.int64));v=decode(t)
        err=float(np.minimum(abs(init-v).max(1),abs(init+v).max(1)).max())
        assert err<1.e-13
        rows=report(t,B,J)
        out[label]=dict(rows=rows,changed=int((t['angle_words']!=orig).sum()),max_signed_delta=err,
            sum_rank=sum(row['mixed_rank']for row in rows),sum_mixed_two=sum(row['mixed_low_two_rank']for row in rows))
        print(label,out[label]['sum_rank'],out[label]['sum_mixed_two'],err)
    Path('gauges.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main(*sys.argv[1:])
