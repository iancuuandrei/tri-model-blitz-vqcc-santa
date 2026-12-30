# SPDX-License-Identifier: Apache-2.0
"""Search the leader high cache with quadratic starting products, then prove each raw circuit."""
import os,sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import runtime89
if __name__=="__main__":runtime89.restrict(os.environ["ASTRA_NATIVE"])
import leaders89 as L, table as t,cache89 as C,kmb77 as km

def emit(q,k,p,opt,hop=None):
    seed,n,anc,start,lim,pool,cut=opt[4:]
    return C.compile_leader_38(q,k,t.GAUGE,sched_seed=seed,n_threads=1,n_pref_lock=n,n_keep_anc_override=anc,prefix_start=start,budget=lim,pairs_cached=p,verify=False,pool=pool,cut=cut,hop=hop)
def search(tag,ks,log,start,lim,seed=89):
    q=t.load_table(f'inputs/{tag}.npz')[0]["angle_words"]
    for k in ks:
        now=time.monotonic()
        for op in [(77,96,6,18),(77,128,8,18),(177,96,4,18),(89,128,8,18)]:
            try:p=L.solve(q,k,op);break
            except AssertionError:continue
        else:raise ValueError((tag,k))
        opts=op+((seed,12,2,start,lim,36,24) if k else (seed,12,9,start,lim,24,17))
        print(tag,k,opts,flush=True)
        try:
            raw,st=emit(q,k,p,opts)
            v=km.verify_kmb_bidirectional(raw,1473,11,7,5,*t.ends(q,k),False)
            assert v['ccx']==st['ccx'] and v['nq']<=128 and v['z_pow']==0
            info=dict(ccx=st['ccx'],stats=st,proof=v,sha256=t.sha256(raw))
            print(tag,k,st["ccx"],st["stalls"],st["n_term"],round(time.monotonic()-now,2),flush=True)
        except (ValueError,AssertionError) as e:
            import traceback
            info=dict(failed=traceback.format_exc())
            print(info,flush=True)
        row=dict(tag=tag,k=k,opts=opts,seconds=round(time.monotonic()-now,3),resource=runtime89.peak(),**info)
        with open(log,"a",encoding="utf8",newline="\n") as o:o.write(json.dumps(row)+"\n")
if __name__=="__main__":
    tag,start,lim,seed,ks=sys.argv[1:]
    search(tag,list(map(int,ks.split(","))),f'verify_logs/cache_{tag}.jsonl',int(start),int(lim),int(seed))
