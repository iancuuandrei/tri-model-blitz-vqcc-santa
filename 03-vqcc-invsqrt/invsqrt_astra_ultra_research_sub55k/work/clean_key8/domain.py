# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""All-input check for both compilers. Uses the independent qhdl BitSim reader."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
from branches import B
from core import ROOT
from build import sha
from oracle import config,words
from numeric import reference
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
    # A hypothetical decoder sees the indicated wires, without a carried bit.
    # A collision is two legal rows sharing the key and requiring different c.
    sets={
        'folded_top5_bit7_divisor':np.zeros(1<<14,np.uint16),
        'folded_top5_bit7_c0':np.zeros(1<<8,np.uint16),
        'all_U_except_bit0_with_d':np.zeros(1<<26,np.uint16),
    }
    from residue import carry_pair
    from verify_logic import run
    from scale import cols
    reachable=np.zeros(1<<19,dtype=bool)
    addresses=np.zeros(128,dtype=bool)
    margin=2**63;max_ratio=0.;worst=0
    for i in range(0,N,65536):
        ix=slice(i,min(i+65536,N))
        x=np.arange(ix.start+1,ix.stop+1,dtype=np.int64)
        k,q,p,u,y,r=words(x,tag)
        assert np.all((u^p)>=0)
        c=(u>>8)-(p>>7)
        assert np.all((c>=-1)&(c<=13))
        assert np.all(((u^(p>>7))&1)==0)
        c0=(u^(u>>8))&1
        assert np.array_equal(c0,c&1)
        # Exactly the five folded control bits, U[7], and parity of C.
        sig=(((u>>8)^(u>>23))>>6)*2+(u>>7&1)
        z=cols(sig>>1,5)+[c0]
        for j in (2,3,4):z[j]=z[j]^(sig&1)
        base,delta=run(carry_pair,dict(zip(carry_pair['inputs'],z)))
        assert np.array_equal(base^(((sig&1)^1)&delta),(c>>1)&1)
        restore=(c>>1)&1
        for j in (2,3,4):z[j]=z[j]^(sig&1)
        h0=z[4]^c0^restore^((z[3]^c0^restore)&(z[2]^c0^base))
        h1=z[4]^c0^restore^(z[4]&(c0^restore))
        assert np.array_equal(h0,(-c>>2)&1)
        assert np.array_equal(h1,(-c>>3)&1)
        reachable[p&524287]=True
        addresses[(sig<<1)|c0]=True
        keys=[(sig<<7)|(q&127),(sig<<1)|c0,((u&1048574)<<6)|(q&127)]
        flags=(1<<(c+1)).astype(np.uint16)
        for t,z in zip(sets.values(),keys):np.bitwise_or.at(t,z,flags)
        assert np.all((y>=1<<25)&(y<1<<26))
        w=y<<k
        obs=w|(w>>26)
        phase=(w+((w>>26)&~127)).astype(np.uint64)<<28
        if fit.get('mode')==4:
            from router import observable
            obs=observable(y,k)
            phase=obs.astype(np.uint64)<<28
        from exception import offset
        phase+=offset(x).astype(np.uint64)<<61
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
    assert not reachable[[253056,253057,253184,253312]].any()
    def count(t):
        return sum(int(np.count_nonzero(z&(z-1))) for z in np.array_split(t,256))
    collisions={k:count(t) for k,t in sets.items()}
    assert collisions['folded_top5_bit7_c0']==0
    del t,sets
    print(tag,'numeric',margin,worst,collisions,flush=True)
    ops,hdr,xq=B.parse_kmx(kmx)
    nq=1+max(max(o.q,default=0) for o in ops)
    assert nq==36
    picks={}
    for i,op in enumerate(ops):
        if op.code!=B.C_ZPOW or op.angle%(1<<61)==0:continue
        angle=op.angle if op.angle<1<<63 else op.angle-(1<<64)
        j=fit['angles'].index(abs(angle))
        assert (angle<0)==fit['mask'][j]
        picks[i]=j
    assert sorted(picks.values())==list(range(33))
    def capture(i,s):
        j=picks[i]
        assert s.act is None and ops[i].cond<0
        observed=B.unpack_bits(s.q[ops[i].q[0]],s.n)
        assert np.array_equal(observed,((features[sl]>>j)&1)^int(fit['mask'][j])),j
    coverage=0
    for lo in range(1,N+1,393216):
        rows=np.arange(lo,min(lo+393216,N+1),dtype=np.int64)
        assert lo==1+coverage
        sl=slice(coverage,coverage+len(rows))
        sim=B.BitSim(ops,rows=rows,num_qubits=nq,x_qubits=xq,outcome='zero')
        sim.run(snaps=list(picks),on_snap=capture)
        assert sim.x_restored() and sim.scratch_clean() and not sim.dirty
        assert np.array_equal(sim.phase_units(),expected[sl])
        coverage+=sim.n
        del sim
    assert coverage==N
    result=dict(variant=tag,rows=N,qubits=nq,observables=len(picks),mask_mismatches=0,
                phase_mismatches=0,margin=margin,worst_margin_x=worst,max_ratio=max_ratio,
                carry_conflicting_keys=collisions,reachable_quotients=int(reachable.sum()),
                carry_addresses=int(addresses.sum()),unreachable_exceptions=[253056,253057,253184,253312],
                carry_mismatches=0,input_restored=True,scratch_clean=True,kmx_sha256=sha(kmx),
                seconds=time.monotonic()-start)
    print(result,flush=True)
    (folder/'domain.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folders',nargs='+')
    for f in ap.parse_args().folders:domain(f)
