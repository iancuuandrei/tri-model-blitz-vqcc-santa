"""Independent accounting and publication. Uses only Python's standard library."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = ROOT / "data/official/puzzles.csv"
BASE = ROOT / "competitors/neon_gen2_mitm_lll/submission_official_1000_v4_151889.csv"
VERIFIER = ROOT / "target/release/elf-calc.exe"
OUT = HERE / "submission_theorem_b_rust.csv"
RESULT = HERE / "results_theorem_b_rust.json"
DONORS = ["submission_championship_v3.csv", "submission_acd_lattice_v3.csv", "submission_official_1000.csv"]
STAGES = ["fused", "warm_lns", "structured", "living", "hybrid", "boundary", "repair", "polish", "recut", "reorder", "recross", "ancestors", "wider", "renewed", "finish"]
CATS = ["dag_big", "dag_med", "mixed", "indep", "tiny"]
LIMITS = [140000,130000,123790,118811]
def require(test, message):
    if not test:
        raise ValueError(message)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(path):
    cmd = [VERIFIER, "verify", "--input", P, "--submission", path]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    m = re.search(r"VERIFIED puzzles=1000 score=(\d+) coverage=InitialAndWrites input_sha256=([a-f0-9]+) submission_sha256=([a-f0-9]+)", r.stdout + r.stderr)
    require(m is not None, r.stdout + r.stderr)
    require(digest(P)==m[2] and digest(path)==m[3], "verification hash mismatch")
    return int(m[1]), r.stdout + r.stderr

def puzzles():
    with P.open(newline="", encoding="utf-8") as file:
        data = {}
        for r in csv.DictReader(file):
            pid = r["id"]
            start, targets = [json.loads(r[k]) for k in ("starting_values", "targets")]
            m = max(targets)
            dec,cnt = Counter(len(str(x)) for x in targets).most_common(1)[0]
            cat = ("tiny" if len(targets)<=5 and m.bit_length()<=10
                  else "indep" if max(start)>40 and min(targets)*10>=m
                  else "mixed" if cnt>=12 and dec>=11 and len(targets)>=20
                  else "dag_big" if m.bit_length()>=45 else "dag_med")
            require(pid not in data and int(r["registers"])==48, pid)
            data[pid]=(start,targets,int(r["value_limit"]),cat)
    require(set(data)=={f"scored_{i:04d}" for i in range(1,1001)}, "unexpected ID set")
    return data

def evaluate(path, data, replay=False):
    lengths = {}
    high = Counter()
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        require(next(reader)==["id","program"], "wrong CSV header")
        for pid, raw in reader:
            require(pid not in lengths and pid in data, pid)
            size = len(raw.encode())
            require(size<=131072, f"{pid} JSON too long")
            prog = json.loads(raw)
            require(type(prog)==list and len(prog)<=4096, pid)
            lengths[pid]=len(prog)
            if not replay:
                continue
            start,targets,limit,_ = data[pid]
            regs = start+[None]*(48-len(start))
            seen = set(start)
            high["program_bytes"] = max(high["program_bytes"],size)
            high["ops"] = max(high["ops"],len(prog))
            for pc,(op,i,j,k) in enumerate(prog):
                require(all(type(x)==int and 0<=x<48 for x in (i,j,k)),pid)
                high["register_index"] = max(high["register_index"],i,j,k)
                a,b = regs[i],regs[j]
                require(a is not None and b is not None,pid)
                if op=="+": v=a+b
                elif op=="-":
                    require(a>b,pid)
                    v=a-b
                elif op=="*": v=a*b
                elif op=="/":
                    require(a%b==0,pid)
                    v=a//b
                else: raise ValueError(f"{pid} step {pc} invalid op")
                require(1<=v<=limit,f"{pid} step {pc} result {v} > {limit}")
                regs[k]=v
                seen.add(v)
            require(set(targets)<=seen, f"missing {pid} {set(targets)-seen}")
    require(set(data)==set(lengths), "incomplete CSV")
    return lengths,dict(high)

def main():
    check_only="--check" in sys.argv
    require(digest(VERIFIER)=="1140c8fa89dc041455168d517a69c7fd0650d2c92c284365dde8acfa0ce8ac23", "verifier changed")
    require(digest(P)=="b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428","wrong puzzles")
    require(digest(BASE)=="09ef2f13114a70ebb01de4a9b401ebb4648e3a139c69a14fb73bed55ea124610","wrong warm start")
    data = puzzles()
    warm,_=evaluate(BASE,data)
    require(sum(warm.values())==verify(BASE)[0]==151889, "warm verification")
    previous = warm
    fused = warm.copy()
    donors=[]
    for src in DONORS:
        f=HERE/src
        counts,_=evaluate(f,data)
        score=verify(f)[0]
        require(score==sum(counts.values()),"donor score")
        donors.append(dict(path=src,score=score,sha256=digest(f)))
        fused={k:min(fused[k],counts[k]) for k in data}
    winners={i:"warm" for i in data}
    history=[]
    checkpoint={}
    for name in STAGES:
        file=HERE/(name+".csv")
        counts,_=evaluate(file,data)
        if name=="fused": require(counts==fused,"wrong donor minimum")
        official,trace=verify(file)
        require(official==sum(counts.values()),"stage score "+name)
        if not check_only:
            (HERE/(name+".verify.log")).write_text(trace,encoding="utf-8")
        require(all(counts[k]<=previous[k] for k in data),name+" regressed")
        for k in data:
            if counts[k]<previous[k]: winners[k]=name
        agg = Counter()
        read = set()
        with (HERE/(name+".tsv")).open(newline="",encoding="utf-8") as f:
            for row in csv.DictReader(f,delimiter="\t"):
                k=row["id"]
                require(k not in read and row["family"]==data[k][-1], "category discrepancy")
                read.add(k)
                require(int(row["warm"])==warm[k] and int(row["out"])==counts[k], f"ledger {name} {k}")
                if name!="fused": require(int(row["in"])==previous[k], f"input {name} {k}")
                for x in ("shifts","hits","cuts","covered","hubs"):
                    agg[x]+=int(row[x])
                agg["reached_44"]+=int(row["bank"]=="44")
        require(all(k in read or counts[k]==previous[k] for k in data),name+" unlogged change")
        history.append(dict(stage=name,score=sum(counts.values()),saved=sum(previous.values())-sum(counts.values()),
                          improved=sum(counts[k]<previous[k] for k in data),processed=len(read),
                          by_category={c:sum(previous[k]-counts[k] for k in data if data[k][-1]==c) for c in CATS},
                          diagnostics=dict(agg),sha256=digest(file)))
        checkpoint[name]=counts
        previous=counts
    source=HERE/(STAGES[-1]+".csv")
    score,text=verify(source)
    lengths,high=evaluate(source,data,True)
    require(score==sum(lengths.values())==sum(previous.values()), "final score mismatch")
    if OUT.exists():
        old,_=evaluate(OUT,data)
        require(all(lengths[k]<=old[k] for k in data),"would overwrite a stronger program")
    if check_only:
        require(digest(OUT)==digest(source),"publication differs from winning checkpoint")
    else:
        tmp=HERE/"pending_theorem_b_rust.csv"
        tmp.write_bytes(source.read_bytes())
        require(digest(tmp)==digest(source),"copy error")
        tmp.replace(OUT)
    again,text=verify(OUT)
    require(again==score,"publication mismatch")
    if not check_only:
        (HERE/"verify_final.log").write_text(text,encoding="utf-8")
    print(text)
    records=[dict(id=k,category=data[k][-1],targets=len(data[k][1]),baseline=warm[k],
                  fused=fused[k],final=lengths[k],saved=warm[k]-lengths[k],
                  saved_after_fusion=fused[k]-lengths[k],winner=winners[k]) for k in sorted(data)]
    bycat={}
    for c in CATS:
        v=[row for row in records if row["category"]==c]
        bycat[c]={"puzzles":len(v),"improved":sum(row["saved"]>0 for row in v),
                  **{k:sum(row[k] for row in v) for k in ("targets","baseline","fused","final","saved","saved_after_fusion")}}
    require([bycat[c]["baseline"] for c in CATS]==[34668,21645,42898,52621,57],"category definitions changed")
    top=sorted(records,key=lambda r:(-r["saved"],r["id"]))[:20]
    obj=dict(score=score,official_score=score,baseline=151889,saved=151889-score,puzzles=len(data),
        targets=sum(len(p[1]) for p in data.values()),improved=sum(r["saved"]>0 for r in records),
        unchanged=sum(r["saved"]==0 for r in records),regressions=0,donor_minimum=sum(fused.values()),
        saved_after_fusion=sum(fused.values())-score,submission=OUT.name,sha256=digest(OUT),threads=12,
        verification=dict(exit_code=0,coverage="InitialAndWrites",cli_output=text.splitlines(),
                          verifier_sha256=digest(VERIFIER),puzzles_sha256=digest(P),baseline_sha256=digest(BASE),
                          independent_python_replay=True,maximums=high),
        categories_inferred=True,by_category=bycat,top_20_drops=top,donors=donors,stages=history,
        additional_savings_to_strictly_beat={str(t):max(score-t+1,0) for t in LIMITS})
    if check_only:
        require(json.loads(RESULT.read_text(encoding="utf-8"))==obj,"results JSON mismatch")
        with (HERE/"per_puzzle.csv").open(newline="",encoding="utf-8") as file:
            recorded=list(csv.DictReader(file))
        expected=[{**row,**{n:checkpoint[n][row["id"]] for n in STAGES}} for row in records]
        require(recorded==[{k:str(v) for k,v in row.items()} for row in expected],"row ledger mismatch")
        print("Exact accounting, row ledger, hashes and Python replay passed.")
        return
    RESULT.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")
    with (HERE/"per_puzzle.csv").open("w",newline="",encoding="utf-8") as file:
        w=csv.DictWriter(file,fieldnames=list(records[0])+[k for k in STAGES if k!="fused"])
        w.writeheader()
        for row in records:w.writerow({**row,**{n:checkpoint[n][row["id"]] for n in STAGES}})
    print("by category",bycat)
    print("stages",[(q["stage"],q["score"],q["saved"]) for q in history])
    print("top 5",top[:5])
    print("improved",obj["improved"],"maxima",high)
if __name__=="__main__":
    main()
