# SPDX-License-Identifier: Apache-2.0
"""Search J=5 constraint counts, with exact grouped interaction updates."""
from time import perf_counter
from group_edits import *
from column_prune import factors,search
from j5_plans import schedules
def designs(q,w,tree,goal):
    u,y,res,e=data(q,w,tree,goal)
    g,h=gradient(q,w,tree,u,y,res)
    pool={}; prices=np.zeros((15,5))
    for j in range(15):
        sl=slice(5*j,5*j+5)
        for k in range(1,5):
            best=np.inf
            for turn in range(1 if k==1 else 4):
                P=factors(k,5,6027+101*j+7*k+turn)
                if turn>0: P[:,k:]=0
                z=plan(q[:,sl],g[:,sl],h[:,sl],k,P)
                z['j']=j
                v=z['cost'].mean(1)
                price=np.sum(np.sort(v)[:int(.87*len(v))])+.03*np.sum(v)
                if price<best:
                    best=price;pool[j,k]=z
            prices[j,k]=best
    # Allocate the required number of parity relations among loaders.
    dp={0:(0.,())}
    for j in range(15):
        nxt={}
        for count,(v,r) in dp.items():
            for k in range(5):
                new=v+prices[j,k]
                if count+k not in nxt or new<nxt[count+k][0]:
                    nxt[count+k]=new,r+(k,)
        dp=nxt
    return pool,{k:v[1] for k,v in dp.items()}

def solve(k,q0,w0,tree,mat,goal,pool,count,root):
    start=perf_counter()
    parts=[pool[j,m] for j,m in enumerate(count) if m]
    small=[dict(j=p["j"],k=p["k"],P=p["P"].tolist()) for p in parts]
    bill,order,tags,masks=search(parts,63,18,6028+k)
    w=w0.reshape(len(q0),-1)[order].reshape(w0.shape)
    q=edit(q0,parts,order,tags,5)
    first=data(q,w,tree,mat)[3]
    print("start",k,count,first,flush=True)
    total=0
    for it in range(66):
        u,y,res,e=data(q,w,tree,goal)
        g,h=gradient(q,w,tree,u,y,res)
        trial,take,prices=proposal(q,w,g,h,parts,masks,1.015 if it<15 else 1.001,False)
        z,n,gain=select(q,w,tree,u,y,res,trial,prices,280)
        if not n: break
        e2=data(z,w,tree,goal)[3]
        assert abs(e2**2-e**2-gain*1.e6)<1.e-6 and e2<e
        q=z;total+=n
        if it%10==0: print(k,it,n,e2,round(perf_counter()-start,1),flush=True)
        if e-e2<.00002 or (it>=32 and e2>20.65 and e-e2<.006): break
    for p,m in zip(parts,masks):
        j=p['j']
        assert np.array_equal(parity(q[:,5*j:5*j+5],p["P"]),address(N,len(q),m))
    score=data(q,w,tree,mat)[3]
    assert np.array_equal(q>>6,(q>>5)&1)
    sha=states.save(root/f"k{k}",q=q,w=w,source_indices=order,edges=tree)
    print("final",k,score,sha,flush=True)
    meta=dict(k=k,initial_mHa=first,e2_mHa=score,sha256=sha,seconds=perf_counter()-start,maps=small,
              masks=[m.tolist() for m in masks],counts=count,accepted_group_edits=total)
    (root/f"k{k}"/"map.json").write_text(json.dumps(meta,indent=2)+"\n")
    return meta

if __name__=="__main__":
    root=HERE/"runs/B28/wider"
    root.mkdir(exist_ok=False)
    inputs=load()
    mat=matrix(inputs);goal=tilted(inputs,mat)
    src=HERE/"submission_28_63_24_tight.npz"
    assert digest(src)=="40b17680e0b03c6ceb033e2e6eb5f2955fb833eb506691a143f59a81e08cd5af"
    with np.load(src,allow_pickle=False) as z:
        q=z["angle_words"][76:];w=z["W"];tree=z["tree_edges"]
    pool,orders=designs(q,w,tree,goal)
    print("profile",[(k,orders[k]) for k in (18,21,24,27,30,40,61) if k in orders],flush=True)
    results=[]
    for k in (18,20,22,24,26,28,30):
        v=solve(k,q,w,tree,mat,goal,pool,orders[k],root)
        results.append(v)
        if v['e2_mHa']>20.04:
            results.append(solve(k-1,q,w,tree,mat,goal,pool,orders[k-1],root))
            break
    (root/"summary.json").write_text(json.dumps(dict(parent=digest(src),results=results),indent=2)+"\n")
    assert "torch" not in __import__("sys").modules
