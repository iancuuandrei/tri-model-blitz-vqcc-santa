# SPDX-License-Identifier: Apache-2.0
"""Serial J=5 GPU refit of a 28/63/24 grid with exact local XOR constraints.
Alternate groupwise weight relaxation with per-row constrained word edits and
a Hungarian assignment to address slots. Check the actual objective in FP64.
"""
import json,os,sys,time,subprocess
from types import SimpleNamespace
import apex
from apex import np, t, HERE, MIB, N, Raw, Native, Log, digest, savejson, layout, tensor, decode, STEP, clock, mem
from train import slot,flush
from quantize import Guided
from tables import Checks
from column_prune import edit,assign,plan,search,address,parity
from column_prune import factors
from j5_plans import schedules
from prune import two_terms
import states

def make_plans(cache,q,g,h,counts,batch=10):
    out=[]
    for j,k in enumerate(counts):
        if not k: continue
        if (j,k) not in cache:
            sl=slice(batch*j,min(75,batch*j+batch))
            P=factors(k,q[:,sl].shape[1],6027+101*j+7*k)
            pkg=plan(q[:,sl],g[:,sl],h[:,sl],k,P)
            pkg["j"]=j
            cache[j,k]=pkg
        out.append(cache[j,k])
    return out

def err(eng,q,w):
    y=tensor(decode(q,eng.edges),w,eng.tie)
    product=y.T@y
    return (1000*np.linalg.norm(product-eng.raw.M),1000*np.linalg.norm(product-eng.raw.target))

def check(q,parts,masks):
    for p,m in zip(parts,masks):
        j=p['j']
        assert np.array_equal(parity(q[:,5*j:5*j+5],p["P"]),address(N,len(q),m))
    assert np.array_equal(q>>6,(q>>5)&1)

def move(eng,q,w,parts,masks,order):
    # Gradient of one quarter of squared Frobenius error for the same
    # tilted matrix that drives the GPU refit. Only real improvements count.
    probe=SimpleNamespace(tie=eng.tie,edges=eng.edges,raw=SimpleNamespace(M=eng.raw.target))
    g,h=two_terms(probe,q,w)
    e0,tilt0=err(eng,q,w)
    for scale in (1.025,1.3,1.8):
        cur=[]
        for p in parts:
            j=p['j']; sl=slice(5*j,5*j+5)
            v=plan(q[:,sl],g[:,sl],h[:,sl]*scale,p['k'],p['P'],allow_gain=True)
            v["j"]=j; cur.append(v)
        raw=q.copy()
        for j in set(range(15))-{p["j"] for p in parts}:
            sl=slice(5*j,5*j+5)
            x=(q[:,sl].astype(int)+64)%128-64
            d=np.rint(-g[:,sl]/(2*scale*STEP*np.maximum(h[:,sl],1.e-23))).clip(-2,2).astype(int)
            raw[:,sl]=((x+d).clip(-32,31)%128).astype("u1")
        _,take,tags=assign(cur,masks,N,w.shape[1])
        for perm in (take,np.arange(len(q))):
            new=edit(raw,cur,perm,tags,5)
            wc=w.reshape(len(q),-1)[perm].reshape(w.shape)
            changes=int(np.sum(new!=q[perm]))
            if not changes: continue
            check(new,parts,masks)
            e,tval=err(eng,new,wc)
            if tval<tilt0-1.e-7:
                eng.log("mixed_edit",scale=scale,edits=changes,permuted=int(np.sum(perm!=np.arange(len(q)))),
                    initial_mHa=e0,final_mHa=e,initial_tilted_mHa=tilt0,final_tilted_mHa=tval)
                return new,wc,order[perm]
    return None

def optimize(eng,setup,source,expire):
    k,first,q,w,parts,masks,order,counts=setup
    log=eng.log
    check(q,parts,masks)
    locked=np.ones(q.shape,bool)
    winner=None
    for i,steps in enumerate((1250,440,360,360,360,360,360,360,360)):
        if i and clock()+14>expire: break
        th=q.astype(float)*STEP
        a,ww,n=eng.solve(th,w,steps,"J5_weights",locked=locked)
        assert np.array_equal(a,th)
        w=ww
        e,tilt=err(eng,q,w)
        log("J5_weights",cycle=i,k=k,steps=n,initial_mHa=first,e2_mHa=e,tilted_mHa=tilt)
        if winner is None or winner[0]>e:
            winner=(e,q,w,order)
        if i==8 or (e>20.3 and i>1): break
        new=move(eng,q,w,parts,masks,order)
        if new is None: break
        q,w,order=new
    e,q,w,order=winner
    check(q,parts,masks)
    assert np.array_equal(order//63,np.arange(len(q))//63)
    assert np.array_equal(np.sort(order),np.arange(len(q)))
    label=f"probe_J5_{k}"
    rec=eng.checks.trial(eng,label,q,w)
    assert abs(e-1000*rec["official"]["error_2"])<1.e-7
    sha=states.save(log.path/label,q=q,w=w,source_indices=order,edges=eng.edges)
    meta=dict(label=label,k=k,initial_mHa=first,e2_mHa=e,archive_sha256=rec["archive_sha256"],
        state_sha256=sha,counts=counts,masks=[m.tolist() for m in masks],source_sha256=source,
        maps=[dict(j=p["j"],k=p["k"],P=p["P"]) for p in parts])
    savejson(log.path/label/"map.json",meta)
    log("mixed_result",stage=True,k=k,e2_mHa=e,initial_mHa=first,state_sha256=sha)
    return meta

def run(log,raw,native,source):
    with np.load(source,allow_pickle=False) as z:
        q=z["angle_words"][N:]
        edges=z["tree_edges"]
        w=z["W"]
    tie=layout(28)[0]
    with Checks(log) as checks:
        eng=Guided(raw,tie,edges,24,native,log)
        eng.checks=checks
        g,h=two_terms(eng,q,w)
        cache={}
        patterns=schedules(q,g,h)
        patterns.extend([(0,0,0,1,1,1,2,1,1,1,2,1,2,1,2),
                         (0,0,0,1,1,1,2,1,2,1,2,1,2,1,2),
                         (0,0,0,1,1,1,2,1,2,1,2,2,2,1,2),
                         (0,0,0,1,0,0,2,2,2,2,2,2,2,2,2),
                         (0,0,0,1,1,1,2,2,2,2,2,2,2,2,2)])
        candidates={}
        for ix,r in enumerate(patterns):
            k=sum(r)
            if k<12: continue
            parts=make_plans(cache,q,g,h,r,5)
            bill,take,need,masks=search(parts,63,15,6060+ix)
            if bill>.014: continue
            q2=edit(q,parts,take,need,5)
            w2=w.reshape(len(q),-1)[take].reshape(w.shape)
            e,_=err(eng,q2,w2)
            log("screen",k=k,counts=r,e2_mHa=e,bill=bill)
            if k not in candidates or candidates[k][1]>e:
                candidates[k]=(k,e,q2,w2,parts,masks,take,r)
        results=[]
        for k in sorted(candidates,reverse=True):
            if candidates[k][1]>20.85 or clock()>log.t0+540: continue
            v=optimize(eng,candidates[k],digest(source),log.t0+620)
            results.append(v)
            if v["e2_mHa"]<=19.805: break
            if len(results)>=5: break
        del eng
    return results

if __name__=="__main__":
    handle=slot()
    apex.B=63
    src=HERE/"submission_28_63_24_tight.npz"
    assert digest(src)=="40b17680e0b03c6ceb033e2e6eb5f2955fb833eb506691a143f59a81e08cd5af"
    assert int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits","-i","0"]))>=4608
    before=mem()
    log=Log(HERE/"runs"/"B28"/"mixed")
    t.set_num_threads(2)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.cuda.init()
    assert "5050" in t.cuda.get_device_name(0)
    t.cuda.set_per_process_memory_fraction(2688*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device="cuda")
    try:
        log("start",stage=True,pid=os.getpid(),preflight_MiB=before,parent_sha256=digest(src),
            shape=[28,63,24],J=5,sources={p.name:digest(p) for p in HERE.glob("*.py")})
        native=Native()
        raw=Raw(); raw.dual()
        log("inputs",stage=True,hashes=raw.hashes)
        opts=run(log,raw,native,src)
        report=dict(status="mixed",shape=[28,63,24],J=5,profiles=opts,wall_s=clock()-log.t0,
            sampled_peak_MiB=log.peak,allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB)
        savejson(log.path/"report.json",report)
        log("done",stage=True,status="mixed",count=len(opts))
    finally:
        flush()
        log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)
