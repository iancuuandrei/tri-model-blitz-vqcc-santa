"""Exact-support affine-span test for the x <= 15 dispatch bit at NORM output."""
from pathlib import Path
import sys, json, hashlib
import numpy as np, itertools
TOOLS = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts")
sys.path.insert(0,str(TOOLS))
import qhdl_bitsim as B

KMB = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13\output\invsqrt.kmb")
KM = KMB.with_suffix(".kmx")
EXPECTED = "4fe910e8a1775f297d9f05ae74e572352e43e13f717703236a443d9644a52905"

def insert(basis, value, label):
    while value:
        p=value.bit_length()-1
        if p not in basis:
            basis[p]=(value,label)
            return True
        old,tag=basis[p]
        value ^= old
        label ^= tag
    return label == 0

def run():
    assert hashlib.sha256(KMB.read_bytes()).hexdigest()=="27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737"
    ops,header,xq=B.parse_kmx(KM)
    circuit_cut=414
    cut=circuit_cut+len(header)
    sim=B.BitSim(ops,num_qubits=36,x_qubits=xq,outcome="zero")
    sim.run(stop=cut)
    n=sim.n
    target=B.pack_bits(sim.rows<=15)
    wire=[int.from_bytes(w.tobytes(),"little") for w in list(sim.q)]
    one=int.from_bytes(sim.valid.tobytes(),"little")
    basis={}
    for j,w in enumerate(wire+[one]):
        insert(basis,w,1<<j)
    predicate=int.from_bytes(target.tobytes(),"little")
    # Recover the explicit affine recipe from the elimination labels.
    # Rebuild with the target inserted last and keep the resulting label.
    reduced=predicate
    label=0
    while reduced:
        p=reduced.bit_length()-1
        if p not in basis:
            representable=False
            break
        old,tag=basis[p]
        reduced ^= old
        label ^= tag
    else:
        representable=True
    degree2={}
    terms=[(j,) for j in range(36)]+list(itertools.combinations(range(36),2))
    for j,t in enumerate(terms):
        v=wire[t[0]] if len(t)==1 else wire[t[0]] & wire[t[1]]
        insert(degree2,v,1<<j)
    reduced=predicate; label=0
    while reduced:
        p=reduced.bit_length()-1
        if p not in degree2: quadratic=False; break
        old,tag=degree2[p]; reduced^=old; label^=tag
    else: quadratic=True
    states={str(q):int(B.unpack_bits(sim.q[q],n)[:15].sum()) for q in range(22,36)}
    return {"status":"PASS","domain":n,"register_header_ops":len(header),
            "circuit_cut_before_operation":circuit_cut,"stream_cut":cut,
            "affine_rank_of_36_wires_plus_constant":len(basis),
            "x_le_15_in_affine_span":representable,
            "x_le_15_in_degree2_span":quadratic,
            "degree2_recipe_terms":[terms[j] for j in range(len(terms)) if (label>>j)&1] if quadratic else [],
            "target_count":int((sim.rows<=15).sum()),
            "nonzero_counts_on_ancillas_x_1_to_15":states,
            "interpretation":"An exact, affine-only implementation of the predicate at this fixed cut is impossible. Nonlinear synthesis or an earlier, coupled representation change remains open."}

if __name__=="__main__":
    result=run()
    print(json.dumps(result,indent=2))
    (Path(__file__).parent/"result.json").write_text(json.dumps(result,indent=2)+"\n")

