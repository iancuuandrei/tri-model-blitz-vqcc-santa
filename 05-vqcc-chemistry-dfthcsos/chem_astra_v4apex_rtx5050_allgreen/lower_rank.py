# SPDX-License-Identifier: Apache-2.0
"""CPU-only J=5 fit of candidates from the exact grouped edit search."""
from compact import *
from endgame import constrained,read_candidate
def main():
    start=clock()
    root=HERE/"runs/B28"
    path=HERE/"submission_28_63_24_tight.npz"
    assert digest(path)=="40b17680e0b03c6ceb033e2e6eb5f2955fb833eb506691a143f59a81e08cd5af"
    parent=json.loads((root/"wider"/"summary.json").read_text())
    assert parent["parent"]==digest(path)
    log=LogCPU(root/"endgame_rank24")
    log("start",name="B28",pid=os.getpid(),stage_name="endgame_rank24",parent_sha256=digest(path),
        source=path.name,scripts={p.name:digest(p) for p in HERE.glob("*.py")})
    candidates=[]
    for v in parent["results"]:
        candidates.append((v,root/"wider"/f"k{v['k']}"))
    for v in json.loads((root/"group_edits"/"summary.json").read_text()):
        src=root/"mixed"/f"probe_J5_{v['k']}"
        m=json.loads((src/"map.json").read_text())
        assert m["source_sha256"]==digest(path)
        candidates.append(({**m,**v},root/"group_edits"/f"k{v['k']}"))
    with np.load(path,allow_pickle=False) as data: origin=data["angle_words"][76:]
    apex.B=63
    raw=Raw(); raw.dual()
    released=[]
    with Checks(log) as checks:
        for v,folder in sorted(candidates,key=lambda x:-x[0]["k"]):
            if v["k"]!=24: continue
            assert digest(folder/"state.json")==v["sha256"]
            z=states.read(folder)
            parts=[dict(k=p["k"],j=p["j"],P=np.array(p["P"],np.uint8)) for p in v["maps"]]
            masks=[np.asarray(m) for m in v["masks"]]
            k=v["k"]
            take=z["source_indices"]
            assert np.array_equal(np.sort(take),np.arange(len(take)))
            assert np.array_equal(take//63,np.arange(len(take))//63)
            eng=SimpleNamespace(keep_words=True,raw=raw,tie=apex.layout(28)[0],edges=z["edges"],checks=checks,log=log)
            out=reset(eng,z["q"],z["w"],f"wide{k}",clock()+480,parts,masks,repair_one=True,trial_e2=19.9499)
            if out is None: continue
            rec,full,rowsel=out
            pool=[rec]+constrained(eng,rec,cap=46.92985,tag="weighted")
            rec=min((x for x in pool if x["gate"]),key=lambda x:x["official"]["error_2"])
            assert np.array_equal(full,read_candidate(eng,rec)["angle_words"])
            if rec["official"]["error_2"]>.01992: continue
            stats=analyze(full)["summary"]
            assert stats["active_bits_modulo_affine"]==sum(stats["active_by_loader_modulo_affine"]["5"])==450-k
            info=dict(parent_sha256=digest(path),archive_sha256=rec["archive_sha256"],rows=len(full),J=5,removed=k,
                source_mode=folder.relative_to(HERE).as_posix(),source_state_sha256=v["sha256"],
                total_active=450-k,summary=stats,loader_counts=v["counts"],relations=verify(full,parts,masks,5),
                source_row_at_each_address=np.r_[rowsel,N+take],
                convention="One-body indices refer to freshly fitted rows. Two-body indices refer to the parent archive. Check t is the XOR of all bits whose local mask has bit t set. It equals the parity of the address masked by address_masks[t].",
                changed_two_body_words=int((origin[take]!=full[N:]).sum()))
            savejson(log.path/"columns.json",info)
            dest=f"submission_28_63_24_j5_rank{450-k}.npz"
            publish(eng,rec,dest)
            released.append(dest)
            break
    assert not t.cuda.is_initialized()
    report=dict(name="B28",shape=[28,63,24],parent_sha256=digest(path),published=released,wall_s=clock()-start,device="cpu")
    savejson(log.path/"report.json",report)
    log("done",**report)
if __name__=="__main__": main()
