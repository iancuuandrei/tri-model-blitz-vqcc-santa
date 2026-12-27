#!/usr/bin/env python3
"""Check whether V155's existing clean-source retire programs (sc8_q18..q21, m7_prog_w24/w23, w22_k6_m7)
ALREADY match all 3,133,452 m=6 inputs (since q16..q21 and w20..w25 only depend on n, not m)!"""
import json
from pathlib import Path

WORK = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_v155_q35_tools")
SRCM = WORK / "v155_src/srcM"
PROGS = WORK / "m6_progs"

def eval_prog(prog, inp_map):
    ins = [inp_map[nm] for nm in prog["inputs"]]
    n = len(ins)
    if "stages" in prog:
        tot = 0
        for stg in prog["stages"]:
            vals = list(ins)
            for g in stg["gates"]:
                a = 0
                for x in g["left"]: a ^= 1 if x == -1 else vals[x]
                b = 0
                for x in g["right"]: b ^= 1 if x == -1 else vals[x]
                vals.append(a & b)
            o = 0
            for x in list(stg["out"]) + [n + j for j in range(stg["internal"], len(stg["gates"]))]:
                o ^= 1 if x == -1 else vals[x]
            tot ^= o
        return tot
    vals = list(ins)
    for g in prog["gates"]:
        a = 0
        for x in g["left"]: a ^= 1 if x == -1 else vals[x]
        b = 0
        for x in g["right"]: b ^= 1 if x == -1 else vals[x]
        vals.append(a & b)
    o = 0
    for x in prog["outputs"][0]:
        o ^= 1 if x == -1 else vals[x]
    return o

pairs = [
    ("m6_q21", SRCM / "fcsup/sc8_q21.prog.json"),
    ("m6_q20", SRCM / "fcsup/sc8_q20.prog.json"),
    ("m6_q19", SRCM / "fcsup/sc8_q19.prog.json"),
    ("m6_q18", SRCM / "fcsup/sc8_q18.prog.json"),
    ("m6_w24", SRCM / "m7_prog_w24.json"),
    ("m6_w23", SRCM / "m7_prog_w23.json"),
    ("m6_w23_bw", SRCM / "m7_prog_w23_bw.json"),
    ("m6_w22", SRCM / "w22_k6_m7.prog.json"),
    ("m6_w22_bw", SRCM / "w22_k6_m7_bw.json"),
]

for prob_nm, ppath in pairs:
    base = prob_nm.split("_bw")[0]
    prob = json.loads((PROGS / f"{base}_prob.json").read_text())
    prog = json.loads(ppath.read_text())
    rows = prob["rows"]
    p_ins = {x["name"]: int(x["tt"], 16) for x in prob["inputs"]}
    tgt = int(prob["target"], 16)
    missing = [nm for nm in prog["inputs"] if nm not in p_ins]
    if missing:
        print(f"{prob_nm:12s} vs {ppath.name:24s}: MISSING inputs {missing}")
        continue
    bad = 0
    for r in range(rows):
        imap = {nm: (tt >> r) & 1 for nm, tt in p_ins.items()}
        got = eval_prog(prog, imap)
        exp = (tgt >> r) & 1
        if got != exp:
            bad += 1
    ng = sum(len(s["gates"]) for s in prog["stages"]) if "stages" in prog else len(prog["gates"])
    print(f"{prob_nm:12s} vs {ppath.name:24s}: inputs={prog['inputs']} gates={ng} bad={bad}/{rows}")
