
def single(raw,native,name,log,args):
    r,c=SHAPES[name]
    tie,labels,inc,p=layout(r)
    log("input",stage=True,shape=[r,B,c],system=ref.SYSTEM,hashes=raw.hashes,
        address_labels=labels if name=="R3L" else [int(labels[0]),int(labels[-1])],
        forced=0,duplicates=0,ordered_pairs=p,distinct=len(labels),physical_rows=N+r*B,
        rows=N+len(labels),gap=raw.gap,tilt=raw.tilt,torch=t.__version__,numpy=np.__version__,
        scipy=scipy.__version__,device=t.cuda.get_device_name(),opts=vars(args),pid=os.getpid())
    u,w,root=polar(raw,r,c,tie,inc,log)
    edges=pooled_tree(u,w,tie,root,log)
    np.save(log.path/"tree_edges.npy",edges)
    snapshots(raw,tie,edges,u,w,log,"initial_polar")
    tied=name in ("R1","R3L")
    eng=Engine(raw,tie,edges,c,native,log)
    if tied:
        pilots=[]
        for typ,(a,b) in [("polar",(u,w)),("random17",random_seed(r,c,len(u),root,tie))]:
            eng.accepted=eng.calls=0
            eng.next_dual=500
            eng.dual=raw.d.copy()
            a,b,k=eng.solve(a,b,2000,typ,check=True)
            merit,_=eng.full(eng.x)
            snapshots(raw,tie,edges,a,b,log,"seed_"+typ,steps=k,merit=merit)
            if k!=2000:
                raise RuntimeError("seed competition did not receive exactly 2000 accepted iterations")
            pilots.append((merit,typ,a,b))
        merit,label,u,w=min(pilots,key=lambda x:x[0])
        log("promotion",seed=label,merit=merit)
        eng.dual=raw.d.copy()
    # Full-strength noise regularization first. Release to the prescribed
    # lower gamma when the continuous capacity remains tight.
    left=args.continuous-(2000 if tied else 0)
    first=min(left,max(500,int(.55*args.continuous)-(2000 if tied else 0)))
    u,w,steps=eng.solve(u,w,first,"continuous",check=not tied)
    mid=snapshots(raw,tie,edges,u,w,log,"flatness",steps=steps,gamma=GAMMA)
    weak=mid["e_c_mHa"]>13.5
    gamma=2.4096e-6 if weak else GAMMA
    u,w,k=eng.solve(u,w,left-first,"continuous-restart",gamma=gamma)
    ec=snapshots(raw,tie,edges,u,w,log,"continuous",steps=eng.accepted,gamma=gamma,
                 max_anchor_drift_mHa=eng.drift)
    log("continuous_gate",e_c_mHa=ec["e_c_mHa"],e_out_mHa=ec["e_out_mHa"],
        allowed=not tied or ec["e_c_mHa"]<=14.5)
    if tied and ec["e_c_mHa"]>14.5:
        return dict(shape=[r,B,c],status="continuous_gate",continuous=ec)
    start=(u,w)
    a=lock(eng,start,40,args.screen,"SHL40")
    b=lock(eng,start,160,args.inner,"SHL160")
    better=lambda z:z[2]["e2_mHa"]
    strong=min((a,b),key=better)
    u2=decode(strong[0],edges)
    tail=lock(eng,(u2,strong[1]),60,args.tail,"soft_tail",keep=.02)
    best=min((strong,tail),key=better)
    best=pair_polish(eng,best)
    log("quantized",stage=True,continuous=ec["e_c_mHa"],
        shl40=better(a),shl160=better(b),soft_tail=better(tail),best=better(best),
        max_anchor_drift_mHa=eng.drift,accepted=eng.accepted,evaluations=eng.calls,
        backtracks=eng.backtracks,anchors=eng.anchors)
    result=finish(eng,best,log.path)
    result.update(shape=[r,B,c],continuous=ec)
    if result["branch_allowed"]:
        # Never enter this path until the zero-reservation file exists
        # and has passed a readback through the official math module.
        assert (log.path/"submission.npz").is_file()
        dc=waterfill(stiffness(u,w,tie,edges),.10)
        d=lock(eng,start,80,args.tail,"DC10",dc=dc)
        d=pair_polish(eng,d,dc=dc)
        folder=log.path.parent/(log.path.name+"_DC10")
        folder.mkdir(exist_ok=False)
        np.savez(folder/"reservations.npz",stride=dc[0].astype("u1"),residue=dc[1].astype("u1"),labels=labels)
        result["DC10"]=finish(eng,d,folder)
    return result

def run(args):
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(2)
    if mem()>0:
        raise RuntimeError("GPU is occupied at cold preflight")
    t.cuda.init()
    if "5050" not in t.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 5050")
    t.cuda.set_per_process_memory_fraction(3072*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device="cuda")
    native=Native()
    if mem()>1200:
        raise RuntimeError("Insufficient headroom for the CUDA runtime")
    reports={}
    order=list(SHAPES) if args.run=="ladder" else [args.run]
    for name in order:
        if name=="R3" and "R2" in reports and reports["R2"]["official"]["error_2"]<.020 and reports["R2"]["passes_chemistry"]:
            continue
        if name=="R3L" and "R1" in reports:
            q=reports["R1"]
            if q.get("status")=="continuous_gate" or q["official"]["error_2"]>.0214:
                continue
        t.cuda.reset_peak_memory_stats()
        log=Log(HERE/"runs"/(name+args.suffix))
        log("start",stage=True,script_sha=digest(__file__),argv=sys.argv[1:])
        try:
            raw=Raw()
            raw.dual()
            record=single(raw,native,name,log,args)
            del raw
            reports[name]=record
            log("done",stage=True,status=record["status"])
            record["wall_s"]=clock()-log.t0
            record["sampled_peak_MiB"]=log.peak
            record["allocator_peak_MiB"]=t.cuda.max_memory_reserved()/MIB
            savejson(log.path/"report.json",record)
        finally:
            gc.collect()
            t.cuda.synchronize()
            t.cuda.empty_cache()
            log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",choices=["ladder",*SHAPES],default="ladder")
    parser.add_argument("--suffix",default="")
    parser.add_argument("--continuous",type=int,default=20000)
    parser.add_argument("--screen",type=int,default=36)
    parser.add_argument("--inner",type=int,default=88)
    parser.add_argument("--tail",type=int,default=100)
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    if args.verify:
        raw=Raw()
        print(json.dumps(readback(raw,args.verify),default=js,indent=2))
        return
    if not all(c.isalnum() or c in "_-" for c in args.suffix):
        parser.error("Use a simple run suffix")
    run(args)

if __name__=="__main__":
    main()

