# SPDX-License-Identifier: Apache-2.0
"""One-body completion and exact verification for the optional J=10 column reduction."""
from column_prune import factors, plan, groups, search, assign, edit, verify, PROFILES, STEP, N
from apex import np, decode, tensor, summary, unpack, savejson, digest, clock
from quantize import matched, absorb_one, active_offsets, gap_retract, rotate
from prune import two_terms, chart_gradient
from resources import analyze
from endgame import read_candidate, publish

def body_one(q1,edges,H,parts,masks,batch=10):
    rows=decode(q1,edges)
    err,_,_,vals,_=matched(H,rows)
    g,amp=chart_gradient(q1,edges,vals[:,None]*(rows@err))
    h=.5*(vals[:,None]*amp)**2
    plans=[]
    for p in parts:
        j=p["j"]; sl=slice(batch*j,min(N-1,batch*j+batch))
        z=plan(q1[:,sl],g[:,sl],h[:,sl],p["k"],p["P"])
        z["j"]=j
        plans.append(z)
    bill,take,need=assign(plans,masks,0,N)
    cand=edit(q1,plans,take,need,batch)
    return cand,take,bill

def budgeted_orders():
    # The first ten rotations are highly sensitive. Also try leaving their
    # low bits unrestricted and putting the constraints on later rotations.
    choices=list(PROFILES)
    for k in [1,2,3,4]:
        for group in [(1,1,2,2,2,3),(1,1,3,3,3,3),(2,2,3,3,3,4),(2,2,4,4,4,4)]:
            if k<=group[-1]:
                choices.append((0,*group,k))
    choices.extend([(0,1,1,1,2,1,2,1),(0,1,1,2,2,2,2,1),(0,1,1,2,2,3,3,1),
                    (0,0,0,0,0,0,1,0),(0,0,0,1,1,0,1,0)])
    return sorted(set(choices),key=lambda x:-sum(x))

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

def column_trial(eng,parent,stem,seconds=560,batch=10):
    raw,log,tie,edges=eng.raw,eng.log,eng.tie,eng.edges
    start=clock()
    z=read_candidate(eng,parent)
    w0=z["W"]
    offset0=z["H2_I"]-w0.sum(1)
    q1=z["angle_words"][:N]; q=z["angle_words"][N:]
    base=parent["official"]
    cap=parent["lambda_cap"]
    assert parent["gate"] and np.array_equal(tie.ravel(),np.arange(len(q)))
    g,h=two_terms(eng,q,w0)
    allowance=(.019947**2-base["error_2"]**2)/(4*STEP**2)
    if allowance<=0.: return None
    log("column_allowance",source=parent["archive_sha256"],allowance=allowance)
    cache={}; options=[]
    if batch==5:
        from j5_plans import schedules
        profiles=schedules(q,g,h)
    else:
        profiles=budgeted_orders()
    for ix,counts in enumerate(profiles):
        if clock()-start>seconds*.52: break
        parts=make_plans(cache,q,g,h,counts,batch)
        bill,take,tags,masks=search(parts,w0.shape[1],9,6060+ix)
        options.append((sum(counts),bill,counts,take,tags,masks))
        log("column_screen",counts=counts,bill=bill,price_ratio=bill/allowance)
    # Choose the largest dimension reduction that passes the full metric.
    options.sort(key=lambda t:(-t[0],t[1]))
    for k,bill,counts,take,tags,masks in options:
        if bill>1.18*allowance: continue
        if clock()-start>seconds: break
        parts=make_plans(cache,q,g,h,counts,batch)
        assert np.array_equal(np.sort(take),np.arange(len(q)))
        assert np.array_equal(take//w0.shape[1],np.arange(len(q))//w0.shape[1])
        q2=edit(q,parts,take,tags,batch)
        w=w0.reshape(len(q),-1)[take].reshape(w0.shape)
        y=tensor(decode(q2,edges),w,tie)
        o=offset0.copy()
        H=raw.base-unpack(o.ravel()@y)
        one,rowsel,bill1=body_one(q1,edges,H,parts,masks,batch)
        rows=decode(one,edges)
        w1,o1=gap_retract(raw,y,w,o)
        yy=tensor(decode(q2,edges),w1,tie)
        m,_=summary(raw,yy,w1,o1,rows)
        e2=1000*np.linalg.norm(yy.T@yy-raw.M)
        log("column_physical",k=k,counts=counts,bill=bill,bill1=bill1,e2_mHa=e2,metrics=m)
        if e2>20.02: continue
        if m["e1_mHa"]>=19.942 or m["lambda_eff"]>cap-.00002:
            if m["e1_mHa"]>=19.942:
                o1=absorb_one(raw,yy,w1,o1,rows,cut=.01970)
            o1=active_offsets(raw,yy,w1,o1,rows,cut=.01976)
            w1,o1=gap_retract(raw,yy,w1,o1)
            w1,o1=rotate(w1,o1,iters=180)
            yy=tensor(decode(q2,edges),w1,tie)
            m,_=summary(raw,yy,w1,o1,rows)
            e2=1000*np.linalg.norm(yy.T@yy-raw.M)
            log("column_corrected",k=k,counts=counts,e2_mHa=e2,metrics=m)
        if m["e1_mHa"]>=19.949 or e2>=19.949 or m["lambda_eff"]>cap or m["E_gap"]<=3.914898:
            continue
        full=np.concatenate([one,q2])
        assert np.array_equal(full>>6,(full>>5)&1)
        relations=verify(full,parts,masks,batch)
        stat=analyze(full)["summary"]
        assert stat["active_bits_modulo_affine"]==sum(stat["active_by_loader_modulo_affine"][str(batch)])==450-k
        rec=eng.checks.trial(eng,f"columns{k}",q2,w1,one,o1)
        assert rec["gate"] and rec["canonical"]
        word_changes=int((q[take]!=q2).sum())
        address_order=np.r_[rowsel,N+take]
        info=dict(parent_sha256=parent["archive_sha256"],archive_sha256=rec["archive_sha256"],rows=len(full),
            seed=6027,J=batch,removed=k,loader_counts=counts,total_active=450-k,summary=stat,
            convention="Zero-based. For each loader and each check t, XOR all bits b in local word j where word_bit_masks[j][b] has bit t set. The result equals parity(physical_address AND address_masks[t]). Each relation holds for all physical rows, including one-body. Omit dependent output columns by GF(2) elimination. No circuit is claimed.",
            relations=relations,source_row_at_each_address=address_order,changed_two_body_words=word_changes,
            changed_one_body_words=int((q1[rowsel]!=one).sum()))
        savejson(log.path/"columns.json",info)
        log("columns",k=k,active=450-k,changed_two_body_words=word_changes,metrics=rec["official"],
            elapsed_in_search_s=clock()-start)
        dest=stem+"_columns.npz"
        publish(eng,rec,dest)
        return dest
    log("columns_miss",seconds=clock()-start)
    return None
