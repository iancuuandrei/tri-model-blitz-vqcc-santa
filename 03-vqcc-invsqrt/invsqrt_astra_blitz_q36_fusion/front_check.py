# SPDX-License-Identifier: Apache-2.0
"""Evidence-only test for the 498-Toffoli division pair.

Run from the evidence directory after extracting source.zip next to this file.
"""
import json,numpy as np
from core import Tape,K,ROOT
from front import front_start
from delta import emit,model
from branches import B,proof
from build import sha

def run():
    base=ROOT/'front4'
    base.mkdir(exist_ok=True)
    file=base/'roundtrip.kmx'
    c=Tape(36)
    k,r,v=front_start(c)
    p=emit(c,r,v,4)
    stages=c.summary()
    price=sum(i+j for stage,_,_,i,j in stages if stage.startswith('D'))
    assert price==498
    mid=len(K.kmx_text(c,list(range(22))).splitlines())-23
    c.ops.extend(c.rev(c.ops))
    file.write_text(K.kmx_text(c,list(range(22))),encoding='ascii',newline='\n')
    ops,_,xq=B.parse_kmx(file)
    sim=B.BitSim(ops,num_qubits=36,x_qubits=xq,outcome='zero')
    sim.run(stop=mid)
    assert sim.n==3133452
    def read(q,signed=False):
        vals=np.zeros(sim.n,np.int32)
        for i,w in enumerate(q):vals|=B.unpack_bits(sim.q[w],sim.n).astype(np.int32)<<i
        if signed:vals-=((vals>>(len(q)-1))<<len(q))
        return vals
    k0=read(k);q0=read(v)+128;p0=read(p,True)
    assert all(not np.any(sim.q[w]) for w in c.free)
    for i in range(0,sim.n,60000):
        ix=slice(i,min(i+60000,sim.n))
        a,b,_,d=model(np.arange(i+1,ix.stop+1),4)
        assert np.array_equal(a,k0[ix]) and np.array_equal(b,q0[ix]) and np.array_equal(d,p0[ix])
    sim.run()
    assert sim.x_restored() and sim.scratch_clean() and not np.any(sim.phase_units())
    del sim,k0,q0,p0
    proof(file)
    res=dict(rows=3133452,qubits=36,f1=4,f2=1,expected_divider_toffolis=price,
             quotient_mismatches=0,dirty=0,stages=stages,kmx_sha256=sha(file))
    print(res,flush=True)
    (base/'check.json').write_text(json.dumps(res,indent=2)+'\n')

if __name__=='__main__':run()
