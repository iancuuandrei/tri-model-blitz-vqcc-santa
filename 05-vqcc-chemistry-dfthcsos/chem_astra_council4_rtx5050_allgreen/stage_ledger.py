#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Make a compact measurement ledger from completed cold run logs."""
import csv
import json
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parent
def get(path):
    return json.loads(path.read_text(encoding="utf-8"))

def collect():
    stages=[]
    monitors=[]
    files=sorted((ROOT/"runs").glob("*/events.jsonl"),key=lambda x:x.stat().st_ctime)
    for path in files:
        case=path.parent.name
        continuous=None
        items=[json.loads(line) for line in path.read_text().splitlines()]
        for x in items:
            if x["tag"]=="monitor":
                monitors.append(dict(run=case,**{k:v for k,v in x.items() if k!="dual_estimate"},**x["dual_estimate"]))
            if x.get("stage_s") is None:
                continue
            if x["tag"]=="continuous":
                continuous=x["e_c_mHa"]
            if x["tag"]=="official":
                metrics=x["metrics"]
                x.update(e1_mHa=metrics["error_1"]*1000,e2_mHa=metrics["error_2"]*1000,
                         E_gap=metrics["E_gap"],Lambda=metrics["Lambda"],lambda_eff=metrics["lambda_eff"],
                         e_out_mHa=stages[-1]["e_out_mHa"])
            stages.append(dict(run=case,tag=x["tag"],stage_s=x["stage_s"],elapsed_s=x["elapsed_s"],
                          smi_MiB=x["smi_MiB"],reserved_peak_MiB=x["reserved_peak_MiB"],
                          allocated_peak_MiB=x["allocated_peak_MiB"],e_c_mHa=x.get("e_c_mHa",continuous),
                          e_out_mHa=x.get("e_out_mHa"),e1_mHa=x.get("e1_mHa"),e2_mHa=x.get("e2_mHa"),
                          E_gap=x.get("E_gap"),Lambda=x.get("Lambda"),lambda_eff=x.get("lambda_eff"),
                          measurement=x.get("hard_probe","official" if x["tag"]=="official" else
                              "integer one-body and two-body" if x["tag"]=="finish" else
                              "locked two-body, nearest one-body" if x.get("e2_mHa") is not None else "event")))
        counts=Counter(x["tag"] for x in items)
        print(case,counts,flush=True)
    for rows,file in [(stages,"stages.csv"),(monitors,"monitors.csv")]:
        if not rows:
            continue
        with (ROOT/file).open("w",encoding="utf-8",newline="") as stream:
            out=csv.DictWriter(stream,fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)

if __name__=="__main__":
    collect()

