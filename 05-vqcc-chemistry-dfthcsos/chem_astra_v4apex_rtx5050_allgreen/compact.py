# SPDX-License-Identifier: Apache-2.0
"""Optional CPU-only B28 finish. Refit the one-body Hamiltonian after modifying
the two-body grid, instead of inheriting the earlier offsets and one-body words.
Keep all parity constraints in the one-body block and check the whole archive.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import sys,json,time
from types import SimpleNamespace
import apex
from apex import np, Raw, HERE, decode, tensor, summary, unpack, savejson, digest, clock, t
from quantize import matched, absorb_one, active_offsets, gap_retract, rotate, soften, one_grid, polish_one
from prune import two_terms, rank_changes, prefix
from column_prune import STEP,N,search,edit,verify
from column_finish import make_plans, body_one
from j5_plans import schedules
from endgame import LogCPU,Checks,publish
from resources import analyze
import states
from gauge import gauge

def reset(eng,q,w,label,expire,parts=None,masks=None,repair_one=False,trial_e2=19.9199):
    raw,log,tie,tree=eng.raw,eng.log,eng.tie,eng.edges
    u=decode(q,tree)
    y=tensor(u,w,tie)
    o0,_=raw.offsets(y,w,steps=4000)
    log("grid",label=label,e2_mHa=1000*np.linalg.norm(y.T@y-raw.M),dual=summary(raw,y,w,o0)[0])
    for step,kappa in enumerate((.078,.091,.065,.097,.052,.086,.073,.040)):
        if clock()+18>expire: return
        o=soften(raw,y,o0,kappa)
        wh,oh=gap_retract(raw,y,w,o)
        yh=tensor(u,wh,tie)
        H=raw.base-unpack(oh.ravel()@yh)
        e2=1000*np.linalg.norm(yh.T@yh-raw.M)
        if e2>=max(19.933,trial_e2):
            log("over_budget",label=label,kappa=kappa,e2_mHa=e2)
            if step>=1: return
            continue
        one=one_grid(H,tree,share=.057 if step%2==0 else .071,inner=56)
        one,rows,err=polish_one(H,one,tree,rounds=15)
        one=gauge(one,tree)[0]
        if parts is not None:
            one,rowsel,bill=body_one(one,tree,H,parts,masks,5)
        rows=decode(one,tree)
        before=np.linalg.norm(matched(H,rows)[0])*1000
        if repair_one and before>19.56:
            from one_repair import repair
            one,after=repair(H,one,tree,parts,rounds=4)
            log("repair",label=label,before_mHa=before,after_mHa=after)
            rows=decode(one,tree)
            before=after
        if before>19.65:
            oh=absorb_one(raw,yh,wh,oh,rows,cut=.01950)
        oh=active_offsets(raw,yh,wh,oh,rows,cut=.01962)
        wf,of=gap_retract(raw,yh,wh,oh)
        wf,of=rotate(wf,of,iters=230)
        yy=tensor(u,wf,tie)
        m,_=summary(raw,yy,wf,of,rows)
        e2=1000*np.linalg.norm(yy.T@yy-raw.M)
        log("refit",label=label,kappa=kappa,before_mHa=before,initial_mHa=1000*err,e2_mHa=e2,metrics=m)
        if m["e1_mHa"]>=19.949 or e2>=trial_e2 or m["lambda_eff"]>46.929999 or m["E_gap"]<=3.914898:
            continue
        if parts is None:
            # Thin the one-body grid too, on the newly measured Hamiltonian.
            from prune import chart_gradient
            H=raw.base-unpack(of.ravel()@yy)
            e1=m["e1_mHa"]
            for bit,share in enumerate((.66,.86,.968,.99,.999)):
                budget=np.sqrt(e1*e1+share*max(0.,19.91**2-e1*e1))
                er,_,_,vals,_=matched(H,rows)
                grad,amp=chart_gradient(one,tree,vals[:,None]*(rows@er))
                ids,v=rank_changes(one,bit,grad,.5*(vals[:,None]*amp)**2)
                def trial(cand):
                    nextrows=decode(cand,tree)
                    loss=1000*np.linalg.norm(matched(H,nextrows)[0])
                    return (cand,nextrows) if loss<=budget else None
                n,got=prefix(one,ids,v,trial,180)
                if got: one,rows=got
            one=gauge(one,tree)[0]
        full=np.concatenate([one,q])
        assert np.array_equal(full>>6,(full>>5)&1)
        rec=eng.checks.trial(eng,label,q,wf,one,of)
        assert rec["gate"] and rec["canonical"]
        return rec, full, (rowsel if parts is not None else None)

def constrained(eng,z,expire,meta):
    tree=eng.edges
    w0=z["W"]; q=z["angle_words"][N:]
    g,h=two_terms(eng,q,w0)
    cache={}; probes=[]
    for ix,counts in enumerate(schedules(q,g,h)):
        k=sum(counts)
        if not 6<=k<=20: continue
        if clock()+55>expire: break
        parts=make_plans(cache,q,g,h,counts,5)
        bill,take,tags,masks=search(parts,w0.shape[1],20,6060+ix)
        if bill>.0043: continue
        q2=edit(q,parts,take,tags,5)
        w=w0.reshape(len(q),-1)[take].reshape(w0.shape)
        y=tensor(decode(q2,tree),w,eng.tie)
        e=1000*np.linalg.norm(y.T@y-eng.raw.M)
        eng.log("probe",checks=k,counts=counts,bill=bill,e2_mHa=e)
        if e<19.933:
            probes.append((-k,e,ix,counts,take,q2,w,masks))
    mixed=eng.log.path.parent/"mixed"
    if (mixed/"report.json").is_file():
        for v in json.loads((mixed/"report.json").read_text())["profiles"]:
            if v["e2_mHa"]>19.936: continue
            folder=mixed/v["label"]
            assert v["source_sha256"]==meta and digest(folder/"state.json")==v["state_sha256"]
            a=states.read(folder)
            assert np.array_equal(a["edges"],tree)
            fixedparts=[dict(k=p["k"],j=p["j"],P=np.array(p["P"],np.uint8)) for p in v["maps"]]
            probes.append((-v["k"],v["e2_mHa"],-1,v["counts"],a["source_indices"],a["q"],a["w"],v["masks"],fixedparts))
    probes.sort(key=lambda t:t[:3])
    attempted=set()
    for probe in probes:
        nk,e,ix,counts,take,q2,w,masks=probe[:8]
        masks=[np.asarray(m) for m in masks]
        if nk in attempted: continue
        if clock()+55>expire: break
        k=-nk; attempted.add(nk)
        parts=probe[8] if ix<0 else make_plans(cache,q,g,h,counts,5)
        out=reset(eng,q2,w,f"joint{k}",min(expire,clock()+115),parts,masks)
        if out is None: continue
        rec,full,rowsel=out
        stats=analyze(full)["summary"]
        assert stats["active_bits_modulo_affine"]==sum(stats["active_by_loader_modulo_affine"]["5"])==450-k
        info=dict(parent_sha256=meta,archive_sha256=rec["archive_sha256"],rows=len(full),J=5,removed=k,
            source_mode="gpu_mixed" if ix<0 else "cpu",total_active=450-k,summary=stats,loader_counts=counts,relations=verify(full,parts,masks,5),
            source_row_at_each_address=np.r_[rowsel,N+take],
            convention="One-body source indices refer to the freshly refitted one-body block. Two-body indices refer to the parent archive. Output check bit t is the XOR of all bits whose local mask has bit t set. It equals the parity of the address masked by address_masks[t].",
            changed_two_body_words=int((q[take]!=q2).sum()))
        savejson(eng.log.path/"columns.json",info)
        name="submission_28_63_24_j5_columns.npz"
        publish(eng,rec,name)
        return rec,name

def sparse(eng,z,expire):
    w=z["W"]; tree=eng.edges; raw=eng.raw
    source=z["angle_words"][N:]
    for cap in (19.842,19.65,19.42):
        if clock()+55>expire: break
        q=source.copy()
        y=tensor(decode(q,tree),w,eng.tie)
        start=1000*np.linalg.norm(y.T@y-raw.M)
        for bit,share in enumerate((.71,.90,.97,.994,1.)):
            if clock()+30>expire: break
            bound=np.sqrt(start*start+share*max(0.,cap*cap-start*start))
            g,h=two_terms(eng,q,w)
            ids,v=rank_changes(q,bit,g,h)
            def trial(cand):
                y=tensor(decode(cand,tree),w,eng.tie)
                loss=1000*np.linalg.norm(y.T@y-raw.M)
                return (cand,loss) if loss<=bound else None
            n,got=prefix(q,ids,v,trial,12000>>bit)
            if got:
                q,loss=got
                eng.log("sparse_step",bit=bit,cleared=n,bound=bound,e2_mHa=loss)
        q=gauge(q,tree)[0]
        result=reset(eng,q,w,"sparse",expire)
        if result is None: continue
        rec,full,_=result
        src=z["angle_words"]
        eng.log("sparse_diff",changed_words=int((src!=full).sum()),net_new_even_words=int((src&1).sum())-int((full&1).sum()),
            bits_before=[int(((src>>bit)&1).sum()) for bit in range(7)],
            bits_after=[int(((full>>bit)&1).sum()) for bit in range(7)])
        name="submission_28_63_24_aggressive_prune.npz"
        publish(eng,rec,name)
        return rec,name

if __name__=="__main__":
    start=clock()
    root=HERE/"runs"/"B28"
    path=HERE/"submission_28_63_24_tight.npz"
    for line in (HERE/"protected_B28.sha256").read_text().splitlines():
        h,f=line.split("  ")
        assert digest(HERE/f)==h
    assert digest(path)=="40b17680e0b03c6ceb033e2e6eb5f2955fb833eb506691a143f59a81e08cd5af"
    assert digest(path)==json.loads((root/"endgame"/"best.json").read_text())["archive_sha256"]
    log=LogCPU(root/"endgame_compact")
    log("start",name="B28",pid=os.getpid(),stage_name="endgame_compact",parent_sha256=digest(path),
        source=path.name,scripts={p.name:digest(p) for p in HERE.glob("*.py")})
    with np.load(path,allow_pickle=False) as data: z=dict(data)
    apex.B=63
    raw=Raw(); raw.dual()
    with Checks(log) as checks:
        eng=SimpleNamespace(raw=raw,tie=apex.layout(28)[0],edges=z["tree_edges"],checks=checks,log=log)
        recs=[constrained(eng,z,start+475,digest(path)),sparse(eng,z,start+790)]
        assert not t.cuda.is_initialized()
        report=dict(name="B28",shape=list(z["W"].shape),parent_sha256=digest(path),
            published=[v[1] for v in recs if v],wall_s=clock()-start,device="cpu")
        savejson(log.path/"report.json",report)
        log("done",**report)
