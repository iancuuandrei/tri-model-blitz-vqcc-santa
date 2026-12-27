# SPDX-License-Identifier: Apache-2.0
"""Pick the compiler test table using J=5 only. All source archives are immutable."""
import shutil,json
from readback import HERE,digest
from manifest import verify_protected
from loader_map import export
from j5_costs import single
def main():
    verify_protected()
    pool=[]
    for p in sorted(HERE.glob("submission_*_*.npz")):
        v=json.loads(p.with_suffix(".json").read_text())
        assert digest(p)==v["archive_sha256"] and v["passes_chemistry"] and v["gate"]
        m=single(v["shape"],v["official"]["lambda_eff"])
        ranks=export(p)["by_J"]["5"]["loaded_outputs"]
        assert m["Q"] in (390,405)
        pool.append((p,v,m,ranks))
    # Prefer shapes that beat the other measured shapes in both J5 models.
    # Within a shape, prefer the lower sum of ranks across independent loaders.
    by_shape={}
    for p,v,m,ranks in pool:
        shape=tuple(v["shape"])
        criterion=(ranks,v["official"]["lambda_eff"],v["official"]["error_2"])
        if shape not in by_shape or criterion<by_shape[shape][0]:
            by_shape[shape]=(criterion,p,v,m)
    winners=[a for a in by_shape.values() if all(all(a[3][key]<=b[3][key] for key in ("model_48_score","model_neon_score")) for b in by_shape.values())]
    if not winners: winners=list(by_shape.values())
    (n,_,_),src,rec,res=min(winners,key=lambda a:a[3]["model_48_score"])
    dst=HERE/"submission.npz"
    if dst.exists():
        assert digest(dst)==rec["archive_sha256"]
    else:
        shutil.copyfile(src,dst)
        dst.with_suffix(".json").write_text(json.dumps(dict(rec,archive=dst.name,source=src.name),indent=2)+"\n")
    print("Selected",src.name,"J5 active",n,"SHA-256",digest(dst))
    assert digest(dst)==digest(src)
if __name__=="__main__": main()
