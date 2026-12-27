# SPDX-License-Identifier: Apache-2.0
"""Joint four-face search with physical re-fitting and Gray ordering."""
from quartets import *
from quad_oracle import quad_batch,quad_plan
from refine import refine
from gray import tour

def solve(c=32,steps=6,style=6,q=(0,2,2,4),budget=.00055,prefix="quartet"):
    data=get_data()
    u,w,o,e=(data[n] for n in ('u','w','o','edges'))
    g,r=initial(u,w,e,q,12,style)
    orig,w,o=apply_plan(u,g,r),apply_plan(w,g,r),o[g]
    _,cp=leverages(orig,w)
    z=quantize(orig,cp,e,12,q)
    ztest=select_free(z[76:],cp.ravel(),e,12,max(q),budget)
    z[76:]=np.where(ztest<2048,ztest,z[76:])
    uq=unit(decode(z[76:],e,12)).reshape(orig.shape)
    wc,oc,ranks=compress(orig,w,o,c,3.e-5)
    print("ranks",c,int(np.sum(ranks)),flush=True)
    wc,xc,d,iterations=refine(data,uq,wc,oc,steps)
    print("initial metrics",summary(data,xc,wc,oc),flush=True)
    wc,oc=rotate(wc,oc,240)
    wc,oc=jacobi(wc,oc,6)
    xc=factors(uq,wc)
    print("rotated",summary(data,xc,wc,oc),flush=True)
    oc=tune_offset(data,xc,wc,oc,120)
    print("offsets",summary(data,xc,wc,oc),flush=True)
    scale=adjust(data,xc,wc,oc,d)
    wc*=scale
    xc=factors(uq,wc)
    m=summary(data,xc,wc,oc)
    m["error_2"]=float(np.linalg.norm(residual(data,xc)))
    h,ev,vec=one(data,xc,oc)
    anchor=z[2048:2048+76]
    table=signed(np.repeat(vec,76,axis=0),e,12,1<<q[2],np.tile(anchor,(76,1))).reshape(76,76,75)
    dec=decode(table.reshape(-1,75),e,12).reshape(76,76,76)
    cost=(1-np.einsum("ijk,ik->ij",dec,vec)**2)*ev[:,None]**2
    i,j=linear_sum_assignment(cost)
    z[j]=table[i,j]
    m["error_1"]=float(error1(z[:76],e,12,h,ev,vec))
    print("fit",m,flush=True)
    assert m["error_1"]<.020 and m["error_2"]<.020 and m["E_gap"]>3.914898
    order,route=tour(z,indices(),3)
    print("tour",route,flush=True)
    z=z[order]
    idx=(order[76:]-76).reshape(65,60)%60
    uq=uq[np.arange(65)[:,None],idx]
    wc=wc[np.arange(65)[:,None],idx]
    r=r[np.arange(65)[:,None],idx]
    uf,live=decode(z,e,12,True)
    lut=indices()
    for f in range(1,len(q)):
        ids=lut[:,f]<len(z)
        assert not np.any((z[lut[ids,0]]^z[lut[ids,f]])&((1<<q[f])-1))
    batches,words=quad_plan(z,live)
    assert np.array_equal(uf,decode(words,e,12,True)[0])
    counts=[]
    for delta in batches:
        obj,rank=quad_batch(delta,False)
        counts.append(obj.cost["CCX"])
    hcost=layout_cost(65,60,c,12,3,sum(counts),80)
    m.update(hcost,scale=scale,costs=counts,ranks=ranks.tolist(),route=route,
             precision_shared=list(q),free=int(np.sum(~live)),steps=iterations,
             score=hcost["toffoli"]*hcost["qubits"]*m["lambda_eff"])
    print("planned",hcost,counts,m["score"],flush=True)
    np.savez(prefix+".npz",U=uq,W=wc,H2_I=oc+wc.sum(1),tree_edges=e,
             H1_I=data["H1_I"],Hsym_lower=data["Hsym_lower"],angle_words=z,
             care=live,groups=g,rows=r)
    Path(prefix+".json").write_text(json.dumps(m,indent=2))
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--compact",action="store_true")
    if parser.parse_args().compact:
        solve(c=28,steps=15,budget=.0004,prefix="quartet_compact")
    else:
        solve()
