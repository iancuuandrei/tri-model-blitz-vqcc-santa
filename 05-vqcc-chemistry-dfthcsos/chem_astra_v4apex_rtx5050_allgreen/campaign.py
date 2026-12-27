# SPDX-License-Identifier: Apache-2.0
"""Launch serial native V4 stages, sampling VRAM and checking receipts at every boundary."""
import os,sys,datetime,time,json,subprocess
from monitor import HERE, sample, terminal
from pathlib import Path
os.chdir(HERE)
os.environ["DFTHCSOS"]=str(HERE.parents[1]/"data"/"official"/"verifiers"/"dfthcsos")
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
def emit(*args):
    print(datetime.datetime.now().astimezone().isoformat(),*args,flush=True)
def report(name,stage):
    folder=HERE/"runs"/name/stage
    v=json.loads((folder/"report.json").read_text())
    events=list(map(json.loads,(folder/"events.jsonl").read_text().splitlines()))
    if stage.startswith('endgame'):
        assert events[-1]["tag"]=="done"
    else:
        assert events[-1]["tag"]=="cache_clear" and events[-2]["tag"]=="done"
        assert v["allocator_peak_MiB"]<2689 and v["sampled_peak_MiB"]<=4096
    return v
def run(name,stage,source=None):
    assert name in ("B28","R10","B26")
    if (HERE/"runs"/name/stage).exists():
        raise FileExistsError(stage)
    gpu=True
    if stage in ("continuous","lock"): argv=["train.py",name,stage]
    elif stage=="mixed": argv=["mixed.py"]
    elif stage in ("focus","early","late"): argv=["focus.py",name,stage]
    else:
        assert source in ("focus","early","late","lock") and stage=="endgame"
        argv=["endgame.py",name,"--stage",source]
        gpu=False
    smi=sample(name,stage,"before",0)
    if gpu and smi[1]<4608: raise RuntimeError(smi)
    out=HERE/f"{name}_{stage}.log"
    with out.open("x",encoding="utf-8") as f:
        p=subprocess.Popen([sys.executable,"-B","-X","utf8","-u",*argv],stdout=f,stderr=subprocess.STDOUT)
        emit("start",name,stage,p.pid,argv)
        while True:
            try:
                code=p.wait(timeout=12)
                break
            except subprocess.TimeoutExpired:
                try:
                    sample(name,stage,'run',p.pid)
                except (ValueError,subprocess.CalledProcessError) as err:
                    emit("monitor failed",str(err))
    terminal(name,stage,p.pid)
    if code:
        emit("failed",code,out.read_text(encoding="utf-8")[-2200:])
        raise RuntimeError(f"{name} {stage} exited with code {code}")
    v=report(name,stage)
    emit("done",name,stage,round(v["wall_s"],2),v.get("e_c_mHa"),v.get("passes"),v.get("published"))
    return v
def finish(name,stages):
    errors={s:report(name,s)["e2_mHa"] for s in stages}
    choice=min(errors,key=errors.get)
    emit("select",name,errors,choice)
    return run(name,"endgame",choice)
def group(name,continuing=False):
    if continuing:
        report(name,"continuous")
    else:
        run(name,"continuous")
    run(name,"lock")
    run(name,"focus")
    options=["lock","focus"]
    if name=="R10" or 19.90<min(report(name,s)["e2_mHa"] for s in options)<20.65:
        run(name,"early")
        options.append("early")
    if name=="R10" and 19.94<min(report(name,s)["e2_mHa"] for s in options)<20.45:
        run(name,"late")
        options.append("late")
    return finish(name,options)
if __name__=="__main__":
    task,*args=sys.argv[1:]
    if task=="all":
        group("B28")
        group("R10")
    elif task=="continue":
        group("B28",True)
        group("R10")
    elif task=="single":
        run(*args)
    elif task=="group":
        group(*args)
    elif task=="finish":
        finish(args[0],args[1:])
    else: raise ValueError(task)
