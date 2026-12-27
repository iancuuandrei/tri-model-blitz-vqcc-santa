"""Build, optimize, export and verify the island's DFTHC experiment."""
import argparse
import json
from pathlib import Path
import platform
import numpy as np
import scipy
import kickmix as km
from model import N, ETA, E_UPPER, LIMIT, fixture, load, double_factorize
from optimizer import truncate, rotate_copies, localize, organize, quantize, local_tree, balanced_tree, decode
from qrom import plan, fold_batches
from cost import estimate
from verify import export, verify, digest


def search(problem, f, full=True):
    tree = local_tree()
    R,B,C = f.ranks
    rows = []
    ranks = [(R,B,C)]
    if full:
        ranks += [(R-1,B,C), (R,B-2,C), (R,B-1,C), (R,B-1,26),
                  (R,B,20),(R,B,21),(R,B,22),(R,B,23),(R,B,24),(R,B,26)]
    elif C > 2:
        ranks += [(R,B,C-1)]
    variants = []
    for shape in ranks:
        small = truncate(f,*shape)
        error = problem.eps2(small.matrices())
        row = dict(ranks=list(shape),unrounded_eps_2=error,precision_trials=[])
        rows.append(row)
        if error > LIMIT:
            continue
        for cut in ([0.,.002] if full else [0.]):
            spatial = localize(small,cut)
            for beta in (range(10,14) if full else [11,12,13,14,16,18,20,22,24]):
                q, words, m = quantize(problem,spatial,tree,beta)
                row["precision_trials"].append(dict(beta=beta,cutoff=cut,**m))
                if q is not None:
                    # Prefer more free angles when the same precision passes.
                    variants.append((shape,beta,cut,spatial))
                    break
    if not variants:
        raise ValueError("No feasible quantization at the tested ranks and precisions")
    # Keep one localized candidate per rank, selecting the first feasible precision.
    selected = {}
    for shape,beta,cut,spatial in variants:
        if shape not in selected or beta <= selected[shape][0]:
            selected[shape] = beta,cut,spatial
    shortlisted = []
    for shape, (beta,cut,spatial) in selected.items():
        small = rotate_copies(spatial, sweeps=7)
        q,words,m = quantize(problem,small,tree,beta,refine=True)
        if q is None:
            continue
        n = (len(words)-1).bit_length()
        # Estimate with a real, two-order ANF plan before spending time on folds.
        j = min(5, (128-2*n)//beta)
        if j < 1:
            continue
        bs,_ = plan(words,tree,beta,j,orders=2)
        T = sum(b.T for b in bs)
        proxy = estimate(shape,beta,j,T,max(b.anc for b in bs),m['lambda_eff'])
        shortlisted.append((proxy['S'],q,beta,cut,small,words,m))
        print("Rank screen",shape,beta,cut,round(proxy['S']),flush=True)
    if not shortlisted:
        raise ValueError("No candidate passed refinement")
    shortlisted.sort(key=lambda t:t[0])
    plans = []
    best = None
    for ix,(score,q,beta,cut,small,words,m) in enumerate(shortlisted[:3]):
        n = (len(words)-1).bit_length()
        # Address relabeling within a group is free when w follows the permutation.
        candidates = [("local",tree,small)]
        if ix == 0:
            candidates += [("sorted",tree,organize(small)),("dfs",balanced_tree(N,True),small)]
        for label,tr,source in candidates:
            if label == "local":
                qt,tab,metrics = q,words,m
            else:
                qt,tab,metrics = quantize(problem,source,tr,beta,refine=True)
                if qt is None:
                    continue
            for j in ([3,4,5,6,7,8,9] if ix == 0 and label=="local" else [5,4]):
                if beta*j+2*n>128:
                    continue
                bs,filled = plan(tab,tr,beta,j,orders=2)
                fb = fold_batches(bs,n,beta,j)
                for folded, batches in [(False,bs),(True,fb)]:
                    if folded and not any(b.folded for b in fb):
                        continue
                    T = sum(b.T for b in batches)
                    cost = estimate(qt.ranks,beta,j,T,max(b.anc for b in batches),metrics['lambda_eff'])
                    desc = dict(ranks=list(qt.ranks),layout=label,beta=beta,cutoff=cut,J=j,fold=folded,
                                T_pass=T,**metrics,modeled=cost)
                    plans.append(desc)
                    if best is None or cost['S'] < best[0]:
                        best = cost['S'],qt,beta,j,tr,(batches,filled),desc
                        print("Improved",desc,flush=True)
    if best is None:
        raise ValueError("No configuration within cap")
    return best,dict(rank_trials=rows,oracle_trials=plans,
                     shortlist=[dict(ranks=list(q.ranks),beta=beta,cutoff=cut,screen_score=s,**m)
                                for s,q,beta,cut,_,_,m in shortlisted])


def comparison(a,b):
    result = {}
    for key in ["lambda_eff","max_Q_oracle","T_angles","angle_TQ","T_tot","Q_tot","TQ","S"]:
        x = a[key] if key in a else a["modeled"][key]
        y = b[key] if key in b else b["modeled"][key]
        result[key] = dict(before=x,after=y,saved=x-y,reduction_pct=100*(x-y)/x,
                           speedup=x/y if y else None)
    return result


def control(problem, f, tree, full):
    n = (N+f.ranks[0]*f.ranks[1]-1).bit_length()
    for beta in [16,18,20,22,24]:
        q,words,m = quantize(problem,f,tree,beta,refine=not full)
        if q is not None:
            j = (128 - 2*n)//beta
            return q,beta,j,tree,plan(words,tree,beta,j,mode="unary")
    raise ValueError("Seed cannot provide a feasible full-rank control")


def run(directory, path=None, seed_path=None, names=None, only_verify=False):
    directory = Path(directory)
    dest = directory/"results_dfthcsos_astra.json"
    full = path is None
    problem, f = fixture() if full else load(path,seed_path,names)
    if only_verify:
        saved = json.loads(dest.read_text())
        for label, recorded in saved["runs"].items():
            measured = verify(directory/recorded["directory"],problem)
            if measured["factors_sha256"] != recorded["factors_sha256"]:
                raise ValueError("Factors changed")
            for x,y in zip(measured["batches"],recorded["batches"],strict=True):
                if not all(v==y[k] for k,v in x.items()):
                    raise ValueError("Circuit metrics changed")
            for k,v in measured.items():
                if k == "batches":
                    continue
                if isinstance(v,float):
                    if not np.isclose(v,recorded[k],rtol=1e-10,atol=1e-12):
                        raise ValueError(f"{label}: mismatch {k}")
                elif k=="modeled":
                    if not all(np.isclose(a,recorded[k][b],rtol=1e-10,atol=1e-12).all() for b,a in v.items()):
                        raise ValueError(f"{label}: changed cost")
                elif v != recorded[k]:
                    raise ValueError(f"{label}: mismatch {k}")
            print(label,measured["T_pass"],measured["eps_1"],measured["eps_2"],"OK",flush=True)
        return
    if dest.exists():
        raise FileExistsError("Use a fresh output directory or --verify")
    directory.mkdir(exist_ok=True,parents=True)
    if f is None:
        f = double_factorize(problem)
    f.validate()
    best,search_log = search(problem,f,full)
    _,q,beta,j,tr,optimized,desc = best
    report = dict(benchmark="dfthcsos", provenance="synthetic spatial fixture, seed 76113" if full else "user arrays",
                  inputs=[] if full else [dict(file=Path(p).name,sha256=digest(Path(p)))
                                       for p in (path,seed_path) if p],
                  official_score=None, official_baseline=None, official_verified=False,
                  N=N,eta=ETA,E_upper=E_UPPER,core=problem.core,beta1_0=problem.beta1_0,
                  symmetry_shift="fixed from input",selection=desc,
                  score_model="Low Table III proxy, 11 coefficient bits; see README",
                  versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                                kickmix=km.__version__),runs={},search=search_log)
    (directory/"search.json").write_text(json.dumps(search_log,indent=2,allow_nan=False)+"\n")
    def submit(label,dirname,q,beta,j,tr,pair):
        out = directory/dirname
        detail = export(out,pair,q,beta,j,tr)
        row = verify(out,problem)
        row["directory"] = dirname
        for d,info in zip(row["batches"],detail,strict=True):
            d.update(info)
        report["runs"][label] = row
        print("Verified",label,{k:v for k,v in row.items() if k != 'batches'},flush=True)

    submit("candidate","circuits",q,beta,j,tr,optimized)
    submit("matched_unary","controls/matched_unary",q,beta,j,tr,
           plan(optimized[1],tr,beta,j,mode="unary"))
    n = (len(optimized[1])-1).bit_length()
    _,live = decode(optimized[1],tr,beta,True)
    canonical = np.where(live,optimized[1],0)
    plain = plan(canonical,tr,beta,j,mode="fixed",orders=2)
    if plain:
        folded = fold_batches(plain[0],n,beta,j)
        submit("fixed_lut","controls/fixed_lut",q,beta,j,tr,(folded,plain[1]))
    try:
        baseline = control(problem,f,local_tree(),full)
    except ValueError:
        if full:
            raise
        report["baseline_note"] = "Input seed has no feasible unary control at tested precision"
    else:
        submit("baseline","controls/baseline",*baseline)
    candidate = report["runs"]["candidate"]
    report["comparisons"] = {name:comparison(row,candidate)
                             for name,row in report["runs"].items() if name!="candidate"}
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("Wrote",dest,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=Path("."))
    cli.add_argument("--input",type=Path)
    cli.add_argument("--seed-file",type=Path)
    cli.add_argument("--keys",type=json.loads,help='JSON mapping from canonical names to dataset paths')
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    run(args.out,args.input,args.seed_file,args.keys,args.verify)
