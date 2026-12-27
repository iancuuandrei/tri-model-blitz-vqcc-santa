# SPDX-License-Identifier: Apache-2.0
"""All-input check for both compilers. Uses the independent qhdl BitSim reader."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
from branches import B
from core import ROOT
from build import sha
from oracle import config,words,setup
from arithmetic import reference
N=3133452

def domain(folder):
    folder=(ROOT/folder).resolve()
    assert folder.is_relative_to(ROOT)
    design=json.loads((folder/'build.json').read_text())
    tag=design['variant']
    fit=config(tag)
    kmx=folder/'invsqrt.kmx'
    assert sha(kmx)==design['kmx_sha256']
    start=time.monotonic()
    expected=np.empty(N,np.uint64)
    features=np.empty(N,np.int64)
    margin=2**63;max_ratio=0.;worst=0
    for i in range(0,N,65536):
        ix=slice(i,min(i+65536,N))
        x=np.arange(ix.start+1,ix.stop+1,dtype=np.int64)
        k,q,p,u,y,r=words(x,tag)
        from router import observable
        obs=observable(y,k)
        shift=33-fit['bits']
        phase=(obs>>shift).astype(np.uint64)<<(28+shift)
        phase+=np.uint64(fit['bias']%(1<<64))
        for j,d in enumerate(fit['delta']):
            phase+=(((obs>>j)&1)*d).astype(np.uint64)
        target,tol=reference(x)
        err=np.abs((phase-target).view(np.int64))
        slack=tol-err
        assert np.all(slack>0)
        if int(slack.min())<margin:margin=int(slack.min());worst=i+int(slack.argmin())+1
        max_ratio=max(max_ratio,float(np.max(err/tol)))
        expected[ix]=phase
        features[ix]=obs
    assert margin==fit['margin']
    ops,hdr,xq=B.parse_kmx(kmx)
    nq=1+max(max(o.q,default=0) for o in ops)
    assert nq==29+setup(tag)["m"]
    sim=B.BitSim(ops,num_qubits=nq,x_qubits=xq,outcome='zero')
    picks={}
    for i,op in enumerate(ops):
        if op.code!=B.C_ZPOW or op.angle%(1<<61)==0:continue
        angle=op.angle if op.angle<1<<63 else op.angle-(1<<64)
        j=fit['angles'].index(abs(angle))
        assert (angle<0)==fit['mask'][j]
        picks[i]=j
    assert sorted(picks.values())==list(range(33-fit["bits"],33))
    def capture(i,s):
        j=picks[i]
        assert s.act is None and ops[i].cond<0
        observed=B.unpack_bits(s.q[ops[i].q[0]],s.n)
        assert np.array_equal(observed,((features>>j)&1)^int(fit['mask'][j])),j
    sim.run(snaps=list(picks),on_snap=capture)
    assert sim.x_restored() and sim.scratch_clean() and not sim.dirty
    assert np.array_equal(sim.phase_units(),expected)
    result=dict(variant=tag,rows=N,qubits=nq,observables=len(picks),mask_mismatches=0,
                phase_mismatches=0,margin=margin,worst_margin_x=worst,max_ratio=max_ratio,
                input_restored=True,clean_scratch=True,kmx_sha256=sha(kmx),seconds=time.monotonic()-start)
    print(result,flush=True)
    (folder/'domain.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folders',nargs='+')
    for f in ap.parse_args().folders:domain(f)
