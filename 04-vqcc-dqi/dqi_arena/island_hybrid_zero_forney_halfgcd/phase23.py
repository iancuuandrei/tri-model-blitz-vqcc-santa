# SPDX-License-Identifier: Apache-2.0
"""Comparison kernel for an evaluator and a separate inverse derivative."""
from io import StringIO
from random import Random
from field import PUBLIC, apply, mul
from gates import Circuit


def sign(c,locator,evaluator,inverse,mask):
    """Apply the field-product sign without first writing out its 12-bit product."""
    with c.zero(locator) as root:
        x = c.alloc()
        c.gate(root,inverse,x)
        c.product(evaluator,x,mask,out=PUBLIC,phase=True)
        c.gate(root,inverse,c.measure(x),phase=True)


def check():
    import kickmix as km
    import numpy as np
    from dqi.verify_submission_dqi import to_bits
    data = StringIO()
    c = Circuit(data.write,1)
    words = c.words(3)
    sign(c,*words,range(12))
    circuit = km.Circuit(data.getvalue())
    assert circuit.operation_statistics().num_toffoli_like==23
    assert c.peak==36+23
    count = 4096
    rng = Random(2312)
    src,mask,phase = [],[],[]
    for i in range(count):
        u,v,w = (i if i%2 else 0),rng.randrange(4096),rng.randrange(4096)
        M = rng.randrange(4096)
        src.append([u,v,w])
        mask.append([M])
        phase.append(not u and bool((apply(PUBLIC,mul(v,w))&M).bit_count()%2))
    sim = km.Simulator(batch_size=count,seed=217)
    sim.clear_for_shot()
    q = km.array([km.q(i) for i in range(36)])
    b = km.array([km.b(i) for i in range(12)])
    junk = km.array([km.q(i) for i in range(36,c.peak)])
    original = to_bits(np.array(src),12)
    masks = to_bits(np.array(mask),12)
    sim.write_across_shots(q,original)
    sim.write_across_shots(b,masks)
    sim.do(circuit)
    assert np.array_equal(sim.read_across_shots(q),original)
    assert np.array_equal(sim.read_across_shots(b),masks)
    assert np.array_equal(sim.read_phase_flipped_across_shots(),phase)
    assert not sim.read_across_shots(junk).any()
    print('23-Toffoli product phase',count,'PASS',flush=True)


if __name__=='__main__':
    check()
