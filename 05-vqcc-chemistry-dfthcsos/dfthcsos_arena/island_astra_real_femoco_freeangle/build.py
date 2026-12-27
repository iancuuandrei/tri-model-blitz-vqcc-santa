# SPDX-License-Identifier: Apache-2.0
"""Emit the actual kickmix family and a six-array portable submission."""
import json
from pathlib import Path
import numpy as np
import kickmix as km
from oracle import fold_batch,plan
from dfthcsos.scoreinfra.circuits import circuit_costs

KEYS=("U","W","H2_I","H1_I","Hsym_lower","tree_edges")

def build(src=None,out="submission"):
    if src is None:
        src="quartet.npz" if Path("quartet.json").is_file() else "candidate.npz"
    if "quartet" in str(src):
        from quad_oracle import quad_plan as planner,quad_batch as compile_one
    else:
        planner=plan
        compile_one=lambda delta:fold_batch(delta,12,12,5)
    print("Selected",src,flush=True)
    out=Path(out)
    out.mkdir(exist_ok=True)
    if list(out.glob("angle_k_*")) or (out/"submission.npz").exists():
        raise FileExistsError(f"Rebuild in an empty directory, found existing outputs in {out}")
    with np.load(src,allow_pickle=False) as data:
        z=data["angle_words"]
        live=data["care"]
        tables,completed=planner(z,live)
        np.savez(out/"submission.npz",**{k:data[k] for k in KEYS})
    stats=[]
    for i,delta in enumerate(tables):
        circ,rank=compile_one(delta)
        binary=km.Circuit("\n".join(circ.text))
        assert binary.num_qubits==circ.qubits<=128
        assert circ.cost["CCX"]==binary.operation_statistics().num_toffoli_like
        assert circ.cost["Z_POW"]==0 and "Z_POW" not in str(binary)
        binary.to_file(out/f"angle_k_{i}.kmb",format="kmb")
        log=dict(batch=i,rank=rank,histogram=dict(circ.cost),**circuit_costs([binary])[0])
        log["k"]=i
        stats.append(log)
        print(i,rank,circ.qubits,circ.cost["CCX"],len(binary),flush=True)
    Path(f"{out.name}_circuits.json").write_text(json.dumps(stats,indent=2))
    np.save(f"{out.name}_words.npy",completed)
    print("Completed",len(stats),"circuits",flush=True)
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument("design",choices=["pair","quartet","compact"],nargs="?",default="quartet")
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    src,folder={"pair":("candidate.npz","submission"),
                "quartet":("quartet.npz","submission_quad"),
                "compact":("quartet_compact.npz","submission_compact")}[args.design]
    out=(args.out or Path(folder)).resolve()
    if not out.is_relative_to(Path(__file__).parent.resolve()):
        raise ValueError("Choose a build directory inside this island")
    build(src,out)
