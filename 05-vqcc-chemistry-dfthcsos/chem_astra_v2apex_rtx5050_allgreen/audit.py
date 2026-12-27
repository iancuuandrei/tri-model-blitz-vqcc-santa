#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
"""Reopen all archived tables on CPU and verify lineage and gates."""
import argparse
import csv
import time
import json
import sys
sys.dont_write_bytecode = True
from readback import HERE, check, digest, encode, load, np


def write_csv(name,rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fields)
        writer.writeheader()
        writer.writerows(rows)


def events(folder):
    events = [json.loads(line) for line in (folder/"events.jsonl").read_text().splitlines()]
    assert events[0]["tag"]=="start"
    if events[0].get("cpu_only"):
        assert events[-1]["tag"]=="done"
    else:
        assert events[-1]["tag"]=="cache_clear"
        # empty_cache releases unused allocations. A graph may retain
        # some reservation until that training process exits.
        assert 0<=events[-1]["reserved_MiB"]<=events[-1]["reserved_peak_MiB"]
        assert max(e.get("reserved_peak_MiB",0) for e in events)<=3072
    for e in events:
        assert max(e.get("max_anchor_drift_mHa",0),e.get("anchor_drift_mHa",0))<=.0001
    return events


def sources(folder,data):
    refs = dict(data[0]["sources"])
    for row in data:
        if row["tag"]=="lock_source":
            refs["quantize.py"] = row["sha256"]
        if row["tag"]=="projection_source":
            refs["compensate.py"]=row["sha256"]
        if row["tag"]=="aux_sources":
            refs.update(row["sha256"])
    for key,val in refs.items():
        choices = [HERE/key, HERE/"provenance"/folder.name/key]
        assert any(p.is_file() and digest(p)==val for p in choices),(key,val)
    return refs


def inspect_run(inputs,folder):
    data = events(folder)
    report = json.loads((folder/"report.json").read_text())
    refs = sources(folder,data)
    result = dict(status=report["status"],sources=refs,checked={})
    if report["status"]=="continuous_gate":
        assert report["continuous"]["e_c_mHa"]>14.5 and report["shape"]==[14,127,30]
        assert not list(folder.rglob("submission.npz"))
        return data,result
    if "parent" in report:
        parent=folder.parent/report["parent"]
        if report.get("cpu_only"):
            lineage=data[0]
            prev=json.loads((parent/"dfthc_math.json").read_text())
            src=parent/prev["archive"]
            with np.load(src,allow_pickle=False) as base:
                for sub in folder.rglob("*.npz"):
                    with np.load(sub,allow_pickle=False) as z:
                        if report.get("free_gap"):
                            assert np.array_equal(base["angle_words"][76:],z["angle_words"][76:])
                            assert np.array_equal(base["U"],z["U"])
                            continue
                        assert np.array_equal(base["angle_words"],z["angle_words"])
                        assert np.array_equal(base["U"],z["U"])
                        old=base["H2_I"]-base["W"].sum(1)
                        o=z["H2_I"]-z["W"].sum(1)
                        assert np.max(abs(old-o))<1.e-12
                        assert np.max(abs((z["W"]-base["W"])@old[:,:,None]))<1.e-11
        else:
            lineage=next(e for e in data if e["tag"]=="input")
            if report.get("reprice"):
                src=parent/"continuous.npz"
                assert lineage["parent_stage"]=="continuous"
                assert next(e for e in data if e["tag"]=="SHL400")["rounds"]==400
            else:
                src=parent/"candidates"/lineage["parent_stage"]/"candidate.npz"
        assert digest(src)==lineage["parent_sha256"]
        assert digest(folder/"tree_edges.npy")==digest(parent/"tree_edges.npy")
        result["parent"]=report["parent"]
    winner = None
    for name in sorted(folder.rglob("dfthc_math.json")):
        rec = json.loads(name.read_text())
        archive = name.parent/rec["archive"]
        fresh = check(inputs,archive)
        assert fresh["archive_sha256"]==rec["archive_sha256"]
        assert fresh["input_sha256"]==rec["input_sha256"]
        assert not rec["process"]["torch_imported"] and rec["process"]["device"]=="cpu"
        for key in ("passes_chemistry","target","shape_target","tree_sha256","shape","words"):
            assert fresh[key]==rec[key]
        diff = {k:abs(float(a)-float(rec["official"][k])) for k,a in fresh["official"].items()}
        assert max(diff.values())<2.e-9,diff
        if name.parent==folder:
            winner = rec
            assert fresh["passes_chemistry"]==(archive.name=="submission.npz")
            assert rec["archive_sha256"]==report["archive_sha256"]
            with np.load(archive,allow_pickle=False) as z:
                assert np.array_equal(z["tree_edges"],np.load(folder/"tree_edges.npy",allow_pickle=False))
        result["checked"][archive.relative_to(folder).as_posix()]=dict(receipt=fresh,absolute_differences=diff)
        print(folder.name,rec["stage"],max(diff.values()),flush=True)
    assert winner is not None
    assert all(p.relative_to(folder).as_posix() in result["checked"] for p in folder.rglob("*.npz")
               if p.name in ("submission.npz","candidate.npz"))
    assert winner["archive_sha256"]==digest(folder/"candidates"/winner["stage"]/"candidate.npz")
    if any(e["tag"]=="selection" for e in data):
        select = next(e for e in data if e["tag"]=="selection")
        hard = select["hard_e2_mHa"]
        assert hard[select["winner"]]==min(hard.values())
        for label in ("pooled","huffman","cluster"):
            path = "candidates/probe_"+label+"/candidate.npz"
            assert abs(result["checked"][path]["receipt"]["official"]["error_2"]*1000-hard[label])<1.e-9
        assert next(e for e in data if e["tag"]=="SHL320")["rounds"]==320
        for tag,keep in (("relock2",.5),("relock3",.65)):
            assert next(e for e in data if e["tag"]==tag)["keep"]==keep
    return data,result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-price",action="store_true",help="Audit the earlier grids during SHL 400")
    args=parser.parse_args()
    inputs = load()
    verified,stages,monitors,waves = {},[],[],[]
    for folder in sorted((HERE/"runs").iterdir(),key=lambda f:f.stat().st_ctime):
        if args.wait_price and folder.name=="R11_price":
            while not (HERE/"R11_price_after.csv").is_file():
                time.sleep(3.)
        data,verified[folder.name] = inspect_run(inputs,folder)
        for e in data:
            row = dict(run=folder.name,tag=e["tag"])
            row.update({k:v for k,v in e.items() if not isinstance(v,(list,dict))})
            if "metrics" in e:
                x = e["metrics"]
                row.update(e1_mHa=x["error_1"]*1000,e2_mHa=x["error_2"]*1000,E_gap=x["E_gap"],
                           Lambda=x["Lambda"],lambda_eff=x["lambda_eff"])
            if e["tag"]=="monitor":
                row.update(e["dual_estimate"])
                monitors.append(row)
            elif e["tag"]=="wave":
                waves.append(row)
            elif "smi_MiB" in row or row["tag"]=="constraint":
                stages.append(row)
    assert verified
    write_csv("stages.csv",stages)
    write_csv("monitors.csv",monitors)
    write_csv("waves.csv",waves)
    (HERE/"readback.json").write_text(json.dumps(json.loads(encode(verified)),indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
