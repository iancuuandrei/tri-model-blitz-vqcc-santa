# SPDX-License-Identifier: Apache-2.0
"""Independent bit-sliced KMX replay and structural HMR proof over each
legal reachable backend input. Requires the external QHDL_SCRIPTS path.
"""
from short_end import *
from branches import proof_batch,B
from audit_cost import count

def check(j):
    path=HERE/('m6_%d'%j)/'phase_backend.kmx'
    cfg=json.loads((HERE/('body_select%d.json'%j)).read_text())
    built=json.loads((path.parent/'backend.json').read_text())
    assert built['arithmetic']==512.5 and built['kmx_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    audit=count(path)
    assert built['audit']==audit and audit['expected']==512.5
    ops,_,xq,nq=B.load(path)
    assert nq==35 and xq==list(range(21))+list(range(23,32))
    ref=cache()
    total=0;worst=1<<62;first=None
    for start in range(0,N,262144):
        sl=slice(start,min(start+262144,N))
        u,v,k,y,r=data(cfg,sl)
        rows=(u&((1<<21)-1))|(v<<21)|(np.minimum(k,7)<<27)
        proof=proof_batch(path,rows,{})
        proof.pop('seconds');total+=proof.pop('domain')
        if not first:first=proof
        assert first==proof
        b=B.BitSim(ops,rows=rows,num_qubits=nq,x_qubits=xq,outcome='zero')
        b.run()
        assert b.x_restored() and b.scratch_clean() and not b.dirty
        actual=b.phase_units()
        w=T.obs_standard(y,k)
        expected=(w.astype(np.uint64)<<28)+apply(w,cfg['phase_fit']['delta']).astype(np.uint64)
        assert np.array_equal(actual,expected)
        e=(actual-ref[sl]['ref']).view(np.int64)
        worst=min(worst,int(np.min(ref[sl]['tol']-np.abs(e))))
    assert total==N and worst==built['margin']>0
    row=dict(domain=total,margin=worst,phase_mismatches=0,**first)
    save('m6_%d/structural.json'%j,row)
    print(row,flush=True)
if __name__=='__main__':
    check(0);check(1)
