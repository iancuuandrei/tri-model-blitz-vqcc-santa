#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
"""Optional within-run refinement. Only consumes verified V2 hard words.

No path argument or external model. Reconstruct the reference from the
official files, validate the original receipts and preserve the parent.
"""
import argparse
import sys
import json
import os
sys.dont_write_bytecode=True
from apex import (t,np,Raw,Native,Log,digest,layout,savejson,HERE,SHAPES,N,B,
                  clock,MIB,decode,mem,gpu)
from quantize import Guided,lock,pair_polish,finish,Checks
from train_v2apex import flush,claim_slot


class Wide(Guided):
    # Reopen the soft tail as a single larger subproblem. Use a stronger
    # preference for angles near integer words. Keep the high-energy
    # anchors unchanged in the original Givens chart.
    opening=1650
    confidence=1.35
    replay_radius2=.0009

    def set_guide(self,h,mask,threshold):
        rate=np.clip(.011*(mask.mean()/.02)**.74,.001,.12)
        ratio=h/(h+max(1.e-20,threshold))
        self.guide.copy_(gpu(rate*h*ratio**2*(~mask)))


def refine(raw,native,log,parent,record,name):
    r,c=SHAPES[name]
    tie,labels,_,_=layout(r)
    allowed=("SHL320","relock2","relock3","pairs")
    events=[json.loads(line) for line in (parent/"events.jsonl").read_text().splitlines()]
    originals={e["phase"]:e["sha256"] for e in events if e["tag"]=="cpu_checked"}
    assert events[-1]["tag"]=="cache_clear"
    assert record["input_sha256"]==raw.hashes
    assert digest(parent/record["archive"])==record["archive_sha256"]
    trials=[]
    for tag in allowed:
        folder=parent/"candidates"/tag
        receipt=json.loads((folder/"dfthc_math.json").read_text())
        archive=folder/"candidate.npz"
        assert receipt["archive_sha256"]==digest(archive)==originals[tag]
        assert receipt["input_sha256"]==raw.hashes
        trials.append((receipt["official"]["error_2"],tag,archive))
    old,tag,archive=min(trials)
    with np.load(archive,allow_pickle=False) as z:
        edges=z["tree_edges"]
        q=z["angle_words"][N:]
        w=z["W"]
    assert np.array_equal(edges,np.load(parent/"tree_edges.npy",allow_pickle=False))
    assert q.shape==(len(labels),75) and w.shape==(r,B,c)
    np.save(log.path/"tree_edges.npy",edges)
    log("input",stage=True,shape=[r,B,c],rows=len(labels)+N,parent=parent.name,parent_stage=tag,
        parent_sha256=digest(archive),error_mHa=old*1000,hashes=raw.hashes,pid=os.getpid())
    with Checks(log) as checks:
        eng=Wide(raw,tie,edges,c,native,log)
        eng.checks=checks
        candidate=lock(eng,(decode(q,edges),w),156,100,"relock_wide",keep=.015,initial_words=q)
        best=pair_polish(eng,candidate)
        best=min((best,candidate),key=lambda obj:obj[2]["e2_mHa"])
        if best[2]["e2_mHa"]>19.47:
            log("projection_source",sha256=digest(HERE/"compensate.py"))
            from compensate import accelerate
            best=accelerate(eng,best)
        log("refined",stage=True,steps=eng.accepted,max_anchor_drift_mHa=eng.drift,evals=eng.calls,
            e2_mHa=best[2]["e2_mHa"],confidence=eng.confidence,opening=eng.opening)
        return finish(eng,best)


def main(name,suffix):
    parent=HERE/"runs"/(name+suffix)
    record=json.loads((parent/"report.json").read_text())
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(2)
    claim_slot()
    before=mem()
    t.cuda.init()
    assert "5050" in t.cuda.get_device_name(0)
    t.cuda.set_per_process_memory_fraction(3072*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device="cuda")
    native=Native()
    log=Log(parent.with_name(parent.name+"_wide"))
    log("start",stage=True,preflight_MiB=before,sources={p:digest(HERE/p) for p in
        ("wide.py","train_v2apex.py","apex.py","quantize.py","tables.py","readback.py")})
    try:
        raw=Raw()
        raw.dual()
        result=refine(raw,native,log,parent,record,name)
        log("done",stage=True,status=result["status"])
        result.update(parent=parent.name,wall_s=clock()-log.t0,sampled_peak_MiB=log.peak,
                      allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB)
        savejson(log.path/"report.json",result)
    finally:
        flush()
        log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",choices=("R11","R10","R9","R9B"),required=True)
    cli.add_argument("--suffix",default="")
    opts=cli.parse_args()
    if not all(c.isalnum() or c in "_-" for c in opts.suffix):
        cli.error("Use a simple suffix")
    main(opts.run,opts.suffix)
