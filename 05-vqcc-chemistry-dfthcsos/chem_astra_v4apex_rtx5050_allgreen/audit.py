# SPDX-License-Identifier: Apache-2.0
"""Fresh CPU audit of continuous stages, integer candidates, and released tables."""
import json, csv, sys, os, time, hashlib, platform
import states
from j5_costs import single
from loader_map import export, verify_rotations
from manifest import verify_protected
from pathlib import Path
from readback import np, dm, ref, PINS, HERE, OFFICIAL, digest, check, load
from resources import costs, analyze, csv_file, COST_PIN, VERIFY_PIN

def write(path,d):
    path.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda v:v.item())+"\n",encoding="utf-8")

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def verified_again(rec,original):
    assert rec["archive_sha256"]==original["archive_sha256"]
    assert rec["input_sha256"]==original["input_sha256"]==PINS
    delta=max(abs(rec["official"][k]-original["official"][k]) for k in original["official"])
    assert delta<1.e-9 and rec["passes_chemistry"]==original["passes_chemistry"]
    return delta

def check_continuous(inputs,parent):
    raw,fixed=inputs
    s=dm.symmetric_from_lower(fixed["Hsym_lower"],76).astype(float)
    beta=float(fixed["H1_I"].item())-np.trace(s)/2
    report=read(parent/"report.json")
    path=parent/report["state"]/"state.json"
    assert digest(path)==report["sha256"]
    z=states.read(path.parent)
    w=z["w"]
    trial=dm.evaluate_dfthc_vectors(np.vstack([np.eye(76),z["u"]]),w,np.zeros((w.shape[0],w.shape[2])),s,beta,raw,energy_upper=ref.UPPER_ENERGY)
    err=float(trial["error_2"]*1000)
    assert abs(err-report["e_c_mHa"])<1.e-7
    corrected=parent/"gap_corrected"/"state.json"
    z=states.read(corrected.parent)
    u,w,o,tie=z["u"],z["w"],z["o"],z["tie"]
    x=dm.reconstruct_x(u[tie],w)
    h=dm.build_h1_prime(raw["h1_thc"],s,beta,raw["electrons"],o,x)
    v=np.linalg.eigh(h)[1].T
    a=dm.evaluate_dfthc_vectors(np.vstack([v,u]),w,o,s,beta,raw,energy_upper=ref.UPPER_ENERGY)
    for k in ("Lambda","E_gap","lambda_eff"):
        assert abs(a[k]-report["gap_corrected"][k])<1.e-8
    assert abs(1000*a["error_2"]-report["gap_corrected"]["e_c_mHa"])<1.e-7
    return dict(raw_e_c_mHa=err,corrected_sha256=digest(corrected),
        gap_corrected_official_vectors=a,continuous_only=True,
        one_body="Exact continuous eigenvectors used only for the vector diagnostic")

def events(file):
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]

def main():
    start=time.monotonic()
    assert "torch" not in sys.modules and os.environ["CUDA_VISIBLE_DEVICES"]==""
    verify_protected()
    inputs=load()
    result=dict(system=ref.SYSTEM,brot=7,official_directory=str(OFFICIAL),
        input_sha256=dict(**PINS,costs_prepare=COST_PIN,verify=VERIFY_PIN),python=platform.python_version(),
        cpu_audit=dict(pid=os.getpid(),parent_pid=os.getppid(),torch_imported=False,script=digest(__file__)),
        stages={},integer_candidates={},released={},maximum_metric_difference=0.,
        hardware=dict(),score_status="No circuits built or evaluated. Loader counts and total scores are projections only.")
    scores,entropy,words,bits,cands,continuous,waves=[],[],[],[],[],[],[]
    verified={}
    passing_costs=[]
    detailed={}
    for folder in sorted((HERE/"runs").glob("*/*")):
        if not (folder/"report.json").is_file(): continue
        key=folder.relative_to(HERE).as_posix()
        report=read(folder/"report.json")
        all_events=events(folder/"events.jsonl")
        one=dict(report=report,events_sha256=digest(folder/"events.jsonl"),start=all_events[0])
        if folder.name.startswith("continuous"):
            one["vector_readback"]=check_continuous(inputs,folder)
            print(key,"continuous",one["vector_readback"]["raw_e_c_mHa"],flush=True)
            if (folder/"lineage.json").exists():
                info=read(folder/"lineage.json")
                assert all(digest(Path(info["root"])/f)==h for f,h in info["checkpoints"].items())
                one["lineage"]=info
            for event in all_events:
                if event["tag"] in ("initial","restore","cone","extend"):
                    fixed=event.get("gap_corrected",{})
                    continuous.append(dict(run=key,tag=event["tag"],phase=event.get("phase"),
                        steps=event.get("steps"),accepted=event.get("accepted"),beta=event.get("beta"),
                        gamma=event.get("gamma"),raw_e_c_mHa=event["e_c_mHa"],
                        corrected_e_c_mHa=fixed.get("e_c_mHa"),corrected_lambda=fixed.get("lambda_eff"),
                        elapsed_s=event["elapsed_s"]))
        if folder.name in ("lock","focus","early","late"):
            for event in all_events:
                if event["tag"]=="wave":
                    waves.append(dict(run=key,**{k:event[k] for k in ("phase","wave","locked","free","steps","fit_mHa","elapsed_s")}))
                elif event["tag"]=="checkpoint":
                    subfolder=f"turn{event['turn']}_{event['wave']}" if "turn" in event else f"step{event['wave']}"
                    assert digest(folder/subfolder/"state.json")==event["sha256"]
                    z=states.read(folder/subfolder)
                    if "preserved" in event: assert event["preserved"]>0
                    if z["locked"].all(): assert np.allclose(z["theta"]*64/np.pi,np.rint(z["theta"]*64/np.pi),atol=1.e-10,rtol=0.)
        if folder.name in ("focus","early","late"):
            settle=[e for e in all_events if e["tag"]=="settle"]
            assert sum(e["steps"] for e in settle)==3200
            one["settle"]=settle
            one["source"]=next(e for e in all_events if e["tag"]=="source")
            assert digest(HERE/one["source"]["path"])==report["parent_sha256"]
        if folder.name=="lock":
            one["opening"]=[e for e in all_events if e["tag"]=="free_relaxation"]
            assert {e["turn"] for e in one["opening"]}=={2,3} and all(e["locked"]==0 for e in one["opening"])
            assert [sum(e["tag"]=="wave" and e["phase"]==p and e["wave"]==320 and e["free"]==0 for e in all_events)
                for p in ("SHL320","relock2","relock3")]==[1,1,1]
        if "allocator_peak_MiB" in report:
            assert all_events[-1]["tag"]=="cache_clear" and report["allocator_peak_MiB"]<4096
            one["cache_clear"]=all_events[-1]
        result["stages"][key]=one
        for path in sorted(folder.glob("candidates/*/candidate.npz")):
            before=read(path.parent/"dfthc_math.json")
            rec=check(inputs,path)
            assert not rec["process"]["torch_imported"]
            delta=verified_again(rec,before)
            result["maximum_metric_difference"]=max(result["maximum_metric_difference"],delta)
            rec["provisional_one_body"]=before["provisional_one_body"]
            label=path.relative_to(HERE).as_posix()
            rec["first_reader_pid"]=before["process"]["pid"]
            assert not before["process"]["torch_imported"] and before["process"]["pid"]!=all_events[0]["pid"]
            if not rec["provisional_one_body"]:
                assert rec["canonical"]
                with np.load(path,allow_pickle=False) as data:
                    z=data["angle_words"]
                    fingerprint=hashlib.sha256(z.tobytes()).hexdigest()
                    rec["word_sha256"]=fingerprint
                    if fingerprint not in detailed:
                        detailed[fingerprint]=analyze(z)
                    rec["information"]=detailed[fingerprint]["summary"]
            if rec["passes_chemistry"] and not rec["provisional_one_body"]:
                rec["costs"]={"by_J":[single(rec["shape"],rec["official"]["lambda_eff"])]}
                for line in rec["costs"]["by_J"]:
                    passing_costs.append(dict(path=label,**line))
            result["integer_candidates"][label]=rec
            verified[rec["archive_sha256"]]=label
            cands.append(dict(path=label,sha256=rec["archive_sha256"],**rec["official"],
                provisional=rec["provisional_one_body"],passes_chemistry=rec["passes_chemistry"],gate=rec["gate"]))
            print(label,rec["official"]["error_2"]*1000,rec["status"],flush=True)
    for path in sorted(HERE.glob("submission*.npz")):
        rec=check(inputs,path)
        assert rec["passes_chemistry"] and (rec["gate"] or path.name.endswith("_official.npz"))
        if "pruned" in path.name: assert rec["pruning_gate"]
        assert rec["archive_sha256"] in verified
        original=read(path.with_suffix(".json"))
        delta=verified_again(rec,original)
        result["maximum_metric_difference"]=max(result["maximum_metric_difference"],delta)
        rec["original"]=verified[rec["archive_sha256"]]
        with np.load(path,allow_pickle=False) as z:
            q=z["angle_words"]
            stat=analyze(q)
        rec["word_sha256"]=hashlib.sha256(q.tobytes()).hexdigest()
        assert rec["word_sha256"] in detailed
        reportfile=path.stem+"_entropy.json"
        write(HERE/reportfile,stat)
        rec["entropy_file"]=reportfile
        rec["information"]=stat["summary"]
        rec["costs"]={"by_J":[single(rec["shape"],rec["official"]["lambda_eff"])]}
        rec["meets_19_92"]=max(rec["official"][k] for k in ("error_1","error_2"))<=.01992
        map_path=path.with_suffix(".loaders.json")
        mapping=export(path)
        if map_path.is_file():
            assert read(map_path)==mapping
        else:
            write(map_path,mapping)
        j5=mapping["by_J"]["5"]
        assert j5["loaded_outputs"]==sum(rec["information"]["active_by_loader_modulo_affine"]["5"])
        rec["J5"]={"active":j5["loaded_outputs"],"table_verified_addresses":len(q),"map":map_path.name,
                   "map_sha256":digest(map_path),"score_projection":rec["costs"]["by_J"][0]}
        result["released"][path.name]=rec
        for row in rec["costs"]["by_J"]: scores.append(dict(archive=path.name,**row))
        for row in stat["word_columns"]: words.append(dict(archive=path.name,**{k:v for k,v in row.items() if k!="histogram"}))
        for row in stat["bit_columns"]: bits.append(dict(archive=path.name,**row))
        print(path.name,rec["official"],flush=True)
    result["verified_relations"]={}
    for path in (HERE/"runs").glob("*/endgame*/columns.json"):
        info=read(path)
        table=next(HERE/f for f,r in result["released"].items() if r["archive_sha256"]==info["archive_sha256"])
        checks=verify_rotations(table,info)
        result["verified_relations"][str(path.relative_to(HERE).as_posix())]=dict(archive=table.name,J=info["J"],checks=checks,sha256=digest(path))
    write(HERE/"finished_grid_columns.json",detailed)
    csv_file(HERE/"passing_candidate_costs.csv",passing_costs)
    csv_file(HERE/"release_costs.csv",scores)
    csv_file(HERE/"word_entropy.csv",words)
    csv_file(HERE/"bit_entropy.csv",bits)
    csv_file(HERE/"candidates.csv",cands)
    csv_file(HERE/"continuous.csv",continuous)
    csv_file(HERE/"waves.csv",waves)
    stages=[v["report"] for v in result["stages"].values() if "allocator_peak_MiB" in v["report"]]
    result["hardware"]["allocator_peak_MiB"]=max(s["allocator_peak_MiB"] for s in stages)
    result["hardware"]["stage_sample_peak_MiB"]=max(s["sampled_peak_MiB"] for s in stages)
    if (HERE/"devices.csv").exists():
        data=list(csv.reader((HERE/"devices.csv").open()))[1:]
        result["hardware"]["device_sample_peak_MiB"]=max(int(row[5]) for row in data)
        result["hardware"]["boundaries"]=[row for row in data if row[3]!="run"]
    result["cpu_audit"].update(seconds=time.monotonic()-start,archives=len(verified),
        published_count=len(result["released"]),checks=len(cands)+len(result["released"]))
    print(result["cpu_audit"],flush=True)
    assert "torch" not in sys.modules
    covered=set(result["integer_candidates"])|set(result["released"])
    actual={p.relative_to(HERE).as_posix() for p in HERE.rglob("*.npz")}
    assert actual==covered and len(actual)==result["cpu_audit"]["checks"]
    result["cpu_audit"]["files"]=sorted(actual)
    assert len(list(csv.DictReader((HERE/"costs.csv").open())))==936
    result["sweep_sha256"]=digest(HERE/"costs.csv")
    result["j5_sha256"]=digest(HERE/"j5_costs.csv")
    result["protected_sha256"]=digest(HERE/"protected_B28.sha256")
    result["scope"]="Chemistry-only readback. J=5 chosen for compiler follow-up. No compiled score measured."
    result["cpu_audit"]["independent_checker"]=str(dm.__file__)
    gpu_events=[]
    for key,v in result["stages"].items():
        if "cache_clear" in v:
            gpu_events.append((key,v["start"]["pid"],v["start"]["preflight_MiB"],v["report"]["allocator_peak_MiB"],v["report"]["sampled_peak_MiB"]))
    result["hardware"]["gpu_workers"]=gpu_events
    assert result["hardware"]["allocator_peak_MiB"]<2689 and result["hardware"]["device_sample_peak_MiB"]<=4096
    write(HERE/"readback.json",result)

if __name__=="__main__":
    main()
