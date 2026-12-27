#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
"""Reuse only this campaign's own continuous 11/37 output after the ladder.

Keep the measured winner and beta unchanged. Test a longer per-angle price
polish, a smaller confidence adjustment near half-steps and 400 lock waves.
"""
import json
import sys
import os
sys.dont_write_bytecode=True
from apex import (t,np,Raw,Native,Log,digest,layout,savejson,HERE,N,B,clock,MIB,
                  decode,mem,tensor,price,stiffness,gpu)
from quantize import Guided,lock,pair_polish,finish,Checks
from train_v2apex import flush,claim_slot
from compensate import accelerate


class ResponseGuided(Guided):
    """Use the predicted residual curvature for upcoming free rotations.

    For a uniformly rounded angle the unconditioned local loss is h*d^2.
    The price law discounts this by the estimated compensable fraction.
    Fade the guide outside the upcoming band. Near an exact integer the
    periodic penalty has the same second derivative as its local quadratic.
    """
    def set_guide(self,h,mask,threshold):
        rate=.70/(1.+(4*h/2.6e-8)**.385)
        band=h/(h+max(.30*threshold,1.e-20))
        self.guide.copy_(gpu(rate*h*band**2*(~mask)))


def refine(raw,native,log,parent):
    events=[json.loads(line) for line in (parent/"events.jsonl").read_text().splitlines()]
    steps={e["tag"]:e for e in events}
    report=json.loads((parent/"report.json").read_text())
    assert events[-1]["tag"]=="cache_clear" and steps["input"]["hashes"]==raw.hashes
    assert digest(parent/report["archive"])==report["archive_sha256"]
    selection=steps["selection"]
    win=selection["winner"]
    assert win==min(selection["hard_e2_mHa"],key=selection["hard_e2_mHa"].get)
    path=parent/"continuous.npz"
    with np.load(path,allow_pickle=False) as z:
        u,w,tie=z["u"],z["w"],z["tie"]
    assert np.array_equal(tie,layout(11)[0]) and w.shape==(11,B,37)
    y=tensor(u,w,tie)
    ec=1000*np.linalg.norm(y.T@y-raw.M)
    assert abs(ec-steps["continuous"]["e_c_mHa"])<1.e-9
    edges=np.load(parent/"tree_edges.npy",allow_pickle=False)
    with np.load(parent/report["archive"],allow_pickle=False) as z:
        assert np.array_equal(z["tree_edges"],edges)
    np.save(log.path/"tree_edges.npy",edges)
    log("input",stage=True,parent=parent.name,parent_stage="continuous",parent_sha256=digest(path),
        shape=list(w.shape),rows=len(u)+N,e_c_mHa=ec,tree=win,hashes=raw.hashes,pid=os.getpid())
    with Checks(log) as checks:
        eng=ResponseGuided(raw,tie,edges,37,native,log)
        eng.checks=checks
        eng.replay_radius2=.0009
        eng.confidence=.08
        # The price multiplier is calibrated to the first hard-grid loss
        # measured after SHL 320, before any choice of one-body offset.
        baseline=steps["SHL320"]["e2_mHa"]
        estimate=(baseline**2-ec**2)*.25e-6/price(4*stiffness(u,w,tie,edges)).sum()
        eta=float(np.clip(estimate,1.e-5,4.e-5))
        u,w,k=eng.polish(u,w,cycles=32,eta=eta,gamma=1.2e-7)
        y=tensor(u,w,tie)
        log("polish",stage=True,tree=win,steps=k,eta=eta,e_c_mHa=1000*np.linalg.norm(y.T@y-raw.M))
        deep=lock(eng,(u,w),400,110,"SHL400")
        best=deep
        err=lambda item:item[2]["e2_mHa"]
        for j,(keep,waves) in enumerate(((.5,36),(.65,28)),start=2):
            tail=lock(eng,(decode(best[0],edges),best[1]),waves,58,f"relock{j}",
                      keep=keep,initial_words=best[0])
            best=min((best,tail),key=err)
        best=min((best,pair_polish(eng,best)),key=err)
        if 19.48<err(best)<20.05:
            best=accelerate(eng,best)
        log("refined",stage=True,steps=eng.accepted,max_anchor_drift_mHa=eng.drift,evals=eng.calls,
            e2_mHa=err(best),confidence=eng.confidence)
        return finish(eng,best)


def main():
    parent=HERE/"runs"/"R11"
    claim_slot()
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(2)
    before=mem()
    t.cuda.init()
    assert "5050" in t.cuda.get_device_name(0)
    t.cuda.set_per_process_memory_fraction(3072*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device="cuda")
    native=Native()
    log=Log(parent.with_name("R11_price"))
    log("start",stage=True,preflight_MiB=before,sources={p:digest(HERE/p) for p in
        ("reprice.py","train_v2apex.py","apex.py","quantize.py","tables.py","readback.py","compensate.py")})
    try:
        raw=Raw()
        # The independent CPU verifier opens its own full integrals.
        del raw.raw
        raw.dual()
        result=refine(raw,native,log,parent)
        log("done",stage=True,status=result["status"])
        result.update(parent=parent.name,reprice=True,wall_s=clock()-log.t0,sampled_peak_MiB=log.peak,
                      allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB)
        savejson(log.path/"report.json",result)
    finally:
        flush()
        log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)


if __name__=="__main__":
    main()
