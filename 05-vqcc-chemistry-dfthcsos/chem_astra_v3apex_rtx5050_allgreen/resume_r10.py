# SPDX-License-Identifier: Apache-2.0
"""Continue R10 after the first CPU worker's host allocation error.

No re-fitting of the first grid. Preserve the earlier event prefix and append
the independently recovered receipt and the two remaining passes.
"""
import json, os, sys, subprocess, shutil
import apex
from apex import (t,np,HERE,Raw,Native,Log,digest,layout,savejson,STEP,clock,mem,MIB,words)
from quantize import Guided,pair_polish
from tables import Checks
from train_v3 import slot,flush
from relock import relock,measure

BASE=HERE/"runs"/"R10"/"lock"
OLD="eac82f960d5e4d9e1b1d60ce0370b74164c49892e496b10546d55e9a7429667c"
GRID="5feda5cb3cb889936c80425cbbd0faa98238d6ec49c11c7217afebc12c917a4e"
WAVE="3038051e47c332d8cb8910fe2d377404903491883721e6aae636723a5b8e1ed3"

class ContinueChecks(Checks):
    def __init__(self,log):
        self.log=log
        self.path=log.path/"candidates"
        assert not (self.path/"relock2").exists()
        self.process=subprocess.Popen([sys.executable,"-B","-u",str(HERE/"readback.py"),"--stream"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env={**os.environ,"CUDA_VISIBLE_DEVICES":""})
        self.log("cpu_reader",pid=self.process.pid,parent=os.getpid(),script=digest(HERE/"readback.py"))

def fit(log,raw,native,events,receipt):
    with np.load(BASE/"turn1_320.npz",allow_pickle=False) as z:
        th,w,locked,edges=z["theta"],z["w"],z["locked"],z["edges"]
    with np.load(BASE/"candidates/SHL320/candidate.npz",allow_pickle=False) as z:
        assert np.array_equal(edges,z["tree_edges"]) and np.array_equal(w,z["W"])
        assert locked.all() and np.array_equal(words(th),z["angle_words"][76:])
    tie=layout(10)[0]
    e=measure(raw,tie,th,w,edges)
    assert abs(e-1000*receipt["official"]["error_2"])<1.e-7
    assert receipt["input_sha256"]==raw.hashes
    recovery=BASE/"candidates/SHL320/dfthc_math.json"
    assert not recovery.exists()
    savejson(recovery,dict(receipt,stage="SHL320",provisional_one_body=True,recovered=True))
    log("cpu_checked",phase="SHL320",sha256=GRID,metrics=receipt["official"],recovered=True)
    log("retain",stage=True,turn=1,e2_mHa=e,best_e2_mHa=e,recovered=True)
    n=next(v["steps"] for v in events if v["tag"]=="tree_polish")+events[-2]["steps"]
    scores={"SHL320":float(receipt["official"]["error_2"]*1000)}
    best=(words(th),w,dict(e2_mHa=scores["SHL320"]))
    with ContinueChecks(log) as checks:
        eng=Guided(raw,tie,edges,41,native,log)
        eng.checks=checks
        eng.replay_radius2=.0009
        eng.accepted=n
        eng.next_dual=(n//1000+1)*1000
        for turn in (2,3):
            current=relock(eng,(best[0].astype(float)*STEP,best[1]),turn)
            scores[f"relock{turn}"]=current[2]["e2_mHa"]
            best=min((current,best),key=lambda a:a[2]["e2_mHa"])
            log("retain",stage=True,turn=turn,e2_mHa=current[2]["e2_mHa"],best_e2_mHa=best[2]["e2_mHa"])
        pairs=pair_polish(eng,best)
        scores["pairs"]=pairs[2]["e2_mHa"]
        key=min(scores,key=scores.get)
        cfile=log.path/"candidates"/key/"candidate.npz"
        assert digest(cfile)==json.loads((cfile.parent/"dfthc_math.json").read_text())["archive_sha256"]
        result=dict(status="locked",best=key,tree="cluster",passes=scores,
            parent_sha256=next(v["parent_sha256"] for v in events if v["tag"]=="cluster"),
            candidate_sha256=digest(cfile),accepted=eng.accepted,accepted_before_resume=n,
            evals_after_resume=eng.calls,max_anchor_drift_mHa=max(eng.drift,max(v.get("anchor_drift_mHa",0) for v in events)),
            fp64_trials_after_resume=eng.direct_trials,e2_mHa=scores[key],provisional_one_body=True,
            recovered_wave_sha256=WAVE,original_events_sha256=OLD,first_cpu_oom=True)
        del eng
    return result

def main():
    handle=slot()
    assert digest(BASE/"events.jsonl")==OLD and digest(BASE/"turn1_320.npz")==WAVE
    assert digest(BASE/"candidates/SHL320/candidate.npz")==GRID and not (BASE/"report.json").exists()
    receipt=json.loads((HERE/"R10_recovered_receipt.json").read_text())
    assert receipt["archive_sha256"]==GRID and not receipt["process"]["torch_imported"]
    events=[json.loads(line) for line in (BASE/"events.jsonl").read_text().splitlines()]
    assert events[-1]["tag"]=="cache_clear" and events[-2]["wave"]==320 and events[-2]["free"]==0
    assert int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits","-i","0"]))>=4608
    before=mem()
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(2)
    t.cuda.init()
    assert "5050" in t.cuda.get_device_name(0)
    t.cuda.set_per_process_memory_fraction(2688*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device="cuda")
    log=Log.__new__(Log)
    log.path=BASE
    log.peak=events[-1]["peak_sample_MiB"]
    log.laststage=clock()
    log.t0=log.laststage-events[-1]["elapsed_s"]
    shutil.copyfile(BASE/"events.jsonl",BASE/"events_before_resume.jsonl")
    try:
        log("resume",stage=True,pid=os.getpid(),preflight_MiB=before,saved_event_digest=OLD,
            recovered_receipt_sha256=digest(HERE/"R10_recovered_receipt.json"),
            sources={f.name:digest(f) for f in HERE.glob("*.py")})
        native=Native()
        raw=Raw()
        raw.dual()
        result=fit(log,raw,native,events,receipt)
        log("done",stage=True,**result)
        result.update(wall_s=clock()-log.t0,sampled_peak_MiB=log.peak,
            allocator_peak_MiB=max(events[-1]["reserved_peak_MiB"],t.cuda.max_memory_reserved()/MIB),shape=[10,127,41])
        savejson(log.path/"report.json",result)
    finally:
        flush()
        log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)
if __name__=="__main__":
    main()
