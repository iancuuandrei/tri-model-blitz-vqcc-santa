# SPDX-License-Identifier: Apache-2.0
# Modified for Astra 134. See NOTICE.
"""Astra 100 (adapted from Astra 97). Regenerate all gates from the table and scalar schedule choices.

The native solver re-derives the paired planes. Indices in hops select the
successful Gray-code iteration in each expensive prefix search. The solver
reconstructs the product, its address truth table and its linear coordinates.
"""
import json
from pathlib import Path
import numpy as np
import leader,cache89,council96 as terminal,sym85,kmb77
from columns93 import ends,dbits,gd,pack,colbasis,mixes

def planes(words,k):
    x,y=ends(words,k)
    return leader.solve_m8_paired_planes(dbits(x^y),[],[18],77+7919*k,1,96,6)

def lead(words,k,row,pairs):
    x,y=ends(words,k)
    G=[pack(col) for col in gd(words[::8,:5]).T]
    hops=row["hops"]
    if row["method"]=="terminal_38":
        n,pose,seed=(row[key] for key in ("n","pose","seed"))
        assert k>0 and sorted(map(int,hops))==list(range(92-2*n,92))
        base=terminal.highbase(3,{17+i*7:v for i,v in enumerate(G)},184)
        order=terminal.order_pairs(pairs[0],len(base),[terminal.projected(v,184) for v in base.values()],n,pose)
        terminal.HOPS={(seed,int(d)):i for d,i in hops.items()}
        # Retry offsets count discarded RNG draws after a failed prefix walk.
        # The original call still recomputes and checks the chosen rank-one product.
        original=leader._steer_call
        def replay(h,q,g,rng,budget,threads,mask=1):
            if budget<0:
                for _ in range(row.get("skips",{}).get(str(len(q)),0)):
                    rng.integers(1,(1<<62)-1)
            return original(h,q,g,rng,budget,threads,mask)
        leader._steer_call=replay
        try:
            ev,st=terminal.b1cache(order,base,dbits(x^y),k,seed,92,n)
        finally:
            leader._steer_call=original
        assert st["locks"]=={int(d):i for d,i in hops.items()}
        assert st["tail_functional"]==row["T"] and not st["stalls"]
        return terminal.emit38(k,dbits(x^y),base,ev,st)
    seed,n,anc,start,lim,pool,cut=row["sched"]
    opts=dict(sched_seed=seed,n_threads=1,n_pref_lock=n,n_keep_anc_override=anc,prefix_start=start,
              budget=lim,pairs_cached=pairs,verify=False,pool=pool,cut=cut,hop=hops)
    if row["method"]=="preserved_anchors":
        assert k==0
        terminal.prep38=lambda _:((pairs,G),opts)
        results,trials=terminal.b0_tuned(trials=range(row["trial"]+1))
        ops,meta=results["chosen"]
        assert meta["trial"]==row["trial"] and meta["conditional_ccz"]==0
    else:
        assert row["method"]=="leader38"
        ops,meta=cache89.compile_leader_38(words,k,G,**opts)
    assert meta["locks"]==hops
    return ops,meta

def generate(words,row,paired=None):
    k=row["k"]
    terminal.aw=words
    x,y=ends(words,k)
    if row["method"]=="rolling_131":
        import b0_131
        assert k==0
        ops,stats=b0_131.compile131(words,row,planes(words,0))
    elif row["method"]=="gl11_125":
        import gl11_125
        ops,stats=gl11_125.compile125(words,row)
    elif row["method"] in ("sparse_66","shear_555","priority_66","balanced_555"):
        import follow100
        ops,stats=follow100.compile100(words,row)
        assert stats["tail_functional"]==row["T"]
        assert stats["late_writes"]==row["late_writes"] and stats["late_ranks"]==row["late_ranks"]
    elif row["method"]=="terminal_345":
        assert len(colbasis(mixes(dbits(x^y),16))[0])==20
        ops,stats=terminal.b4cache(*row["late"],k,tuple(row["perm"]),row["seed"],row["join"])
        assert stats["tail_functional"]==row["T"]
    elif row["method"]=="omega_12":
        ops,stats=sym85.compile80(x,y,seed=row["seed"],beam=96)
        assert stats["L"]==12 and stats["m"]==16
        stats.update(hi=stats["high"],lo=stats["low"],W=stats["writes"])
    else:
        ops,stats=lead(words,k,row,planes(words,k) if paired is None else paired)
    assert all(op[0] in kmb77.OP for op in ops)
    assert stats["hi"]+stats["lo"]+stats["W"]==row["ccx"]
    return ops,dict(low=stats["lo"],high=stats["hi"],writes=stats["W"])

def compile_loader(words,row,paired=None):
    k=row["k"]
    ops,metadata=generate(words,row,paired)
    raw=kmb77.encode_kmb(ops)
    assert kmb77.encode_kmb(kmb77.decode_kmb(raw)[2])==raw
    v=kmb77.verify_kmb_bidirectional(raw,1473,11,7,5,*ends(words,k),False)
    assert v["nq"]<=128 and v["max_id"]<699050 and v["z_pow"]==0
    assert v["ccx"]==row["ccx"] and v["ops"]==len(ops)
    if "sha256" in row:assert v["sha256"]==row["sha256"]
    return raw,dict(k=k,method=row["method"],ccx=v["ccx"],qubits=v["nq"],ops=v["ops"],
        hmr=v["hmr"],sha256=v["sha256"],max_id=v["max_id"],z_pow=0,transitions=2946,
        hmr_residual=0,**metadata)
