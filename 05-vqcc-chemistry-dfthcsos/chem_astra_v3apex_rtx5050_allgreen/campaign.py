# SPDX-License-Identifier: Apache-2.0
"""Serial native campaign. No command starts a second V3 process on the card."""
from pathlib import Path
import json, os, sys, time, subprocess, datetime, argparse, threading, csv

HERE=Path(__file__).resolve().parent
os.chdir(HERE)
os.environ["DFTHCSOS"]=str(HERE.parents[1]/"data"/"official"/"verifiers"/"dfthcsos")
os.environ["PYTHONDONTWRITEBYTECODE"]="1"

def gpu():
    row=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"],text=True)
    return list(map(int,row.split(",")))

def sample(name,stage,event,pid):
    d=gpu()
    with open("devices.csv","a",newline="") as f:
        csv.writer(f).writerow([datetime.datetime.now().astimezone().isoformat(),name,stage,event,pid,*d])
    return d

def run(name,stage):
    path=HERE/"runs"/name/stage
    if path.exists():
        raise FileExistsError(path)
    cpu=(stage=="endgame")
    cmd=["endgame.py",name] if cpu else ["train_v3.py",name,stage]
    start=time.monotonic()
    while sample(name,stage,"before",0)[1]<4608 and not cpu:
        time.sleep(20)
    logfile=HERE/(name+"_"+stage+".log")
    with logfile.open("x",encoding="utf-8") as file:
        proc=subprocess.Popen([sys.executable,"-B","-X","utf8","-u",*cmd],stdout=file,stderr=subprocess.STDOUT)
        print(datetime.datetime.now().isoformat(),name,stage,"start",proc.pid,flush=True)
        while True:
            try:
                code=proc.wait(timeout=20)
                break
            except subprocess.TimeoutExpired:
                try:
                    sample(name,stage,"run",proc.pid)
                except (ValueError,subprocess.CalledProcessError) as err:
                    print("sample failed",str(err),flush=True)
    after=sample(name,stage,"after",proc.pid)
    if code:
        print(logfile.read_text(encoding="utf-8")[-2200:],flush=True)
        raise RuntimeError(f"{name} {stage} exited with code {code}")
    result=json.loads((path/"report.json").read_text())
    if not cpu:
        last=json.loads((path/"events.jsonl").read_text().splitlines()[-1])
        assert last["tag"]=="cache_clear"
    print(datetime.datetime.now().isoformat(),name,stage,"done",round(time.monotonic()-start,1),
          "GPU",after,"e_c",result.get("e_c_mHa"),"lock",result.get("passes"),
          "files",result.get("published"),flush=True)
    return result

def lock_finish(name):
    run(name,"lock")
    return run(name,"endgame")

def cliffs():
    values={name:run(name,"continuous")["e_c_mHa"] for name in ("B24","B22")}
    best=min(values,key=values.get)
    print("B63",values,"best",best,flush=True)
    if values[best]<=15.2:
        lock_finish(best)
    elif values[best]<=16.5:
        print("B63 requires a longer continuous solve",flush=True)
        return False
    return True

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("part",choices=["all","r11lock","cliffs","r10","single"])
    arg.add_argument("extra",nargs="*")
    a=arg.parse_args()
    if a.part=="all":
        run("R11","continuous")
    if a.part in ("all","r11lock"):
        lock_finish("R11")
    if a.part in ("all","cliffs"):
        if not cliffs():
            return
    if a.part in ("all","r10"):
        run("R10","continuous")
        lock_finish("R10")
    if a.part=="single":
        assert a.extra[0] in ("R11","B24","B22","R10") and a.extra[1] in ("continuous","lock","endgame")
        run(*a.extra)
if __name__=="__main__":
    main()
