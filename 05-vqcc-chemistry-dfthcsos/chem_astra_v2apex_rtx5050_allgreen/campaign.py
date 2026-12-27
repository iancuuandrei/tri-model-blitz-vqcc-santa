#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
"""Serial native Windows launcher. One training interpreter owns the GPU."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def sample(path,stage,name):
    smi = subprocess.check_output(["nvidia-smi","-i","0",
        "--query-gpu=name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits"],text=True).strip()
    with path.open("a",encoding="utf-8") as f:
        print(datetime.now().astimezone().isoformat(),stage,name,smi,sep=",",file=f)
    print(stage,name,smi,flush=True)


def record(name):
    folder = ROOT/"runs"/name
    rec = json.loads((folder/"report.json").read_text())
    if rec["status"]!="continuous_gate":
        data = (folder/rec["archive"]).read_bytes()
        if hashlib.sha256(data).hexdigest()!=rec["archive_sha256"]:
            raise ValueError(f"{name} archive changed")
        print(name,rec["official"],flush=True)
    else:
        print(name,rec["status"],rec["continuous"]["e_c_mHa"],flush=True)
    return rec


def wide(job,suffix,rec,path):
    # A wider relock is an extension of the same shape. Never accept
    # a different tree or any file outside this run's own lineage.
    if job not in ("R11","R10") or rec["shape_target"] or rec["official"]["error_2"]>.0215:
        return
    name=job+suffix+"_wide"
    sample(path,"before",name)
    with (ROOT/(name+".log")).open("xb") as f:
        cmd=[sys.executable,"-B","-u","wide.py","--run",job,"--suffix",suffix]
        status=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
    sample(path,"after",name)
    if status==0:
        record(name)
    else:
        print(name,"failed",status,flush=True)


def run(suffix,after_r11):
    path = ROOT/("gpu"+suffix+".csv")
    with path.open("x",encoding="utf-8") as f:
        print("timestamp,event,run,device,used_MiB,total_MiB,util_percent",file=f)
    r9 = None
    for job in ("R11","R10","R9","R9B","T14"):
        name = job+suffix
        if after_r11 and job=="R11":
            rec=record(name)
            sample(path,"after",name)
            wide(job,suffix,rec,path)
            continue
        if job=="R9B" and not .020<=r9["official"]["error_2"]<=.0215:
            continue
        sample(path,"before",name)
        with (ROOT/(name+".log")).open("xb") as f:
            cmd = [sys.executable,"-B","-u","train_v2apex.py","--run",job,"--suffix",suffix]
            try:
                subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
            finally:
                sample(path,"after",name)
        done = record(name)
        wide(job,suffix,done,path)
        if job=="R9":
            r9 = done


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--suffix",default="")
    cli.add_argument("--after-r11",action="store_true",help="Require an existing completed R11 receipt")
    opts = cli.parse_args()
    if not all(c.isalnum() or c in "_-" for c in opts.suffix):
        cli.error("Use a simple suffix")
    run(opts.suffix,opts.after_r11)
