# SPDX-License-Identifier: Apache-2.0
"""Bounded paired-plane beam and high-cache schedule search for both V7 tables."""
from pathlib import Path
import os,sys,time,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import runtime89
if __name__=="__main__":
    runtime89.restrict(os.environ["ASTRA_NATIVE"])
import leader as l, table as t, kmb77

def solve(q,k,opts):
    seed,beam,rep,dt=opts[:4]
    x,y=t.ends(q,k)
    return l.solve_m8_paired_planes(t.dbits(x^y),[],[dt],seed+7919*k,1,beam,rep)
def emit(q,k,pairs,opts):
    seed,n,anc,slack=opts[4:]
    return l.compile_leader_38(q,k,t.GAUGE,sched_seed=seed,n_threads=1,n_pref_lock=n,n_keep_anc_override=anc,
                lock_slack=slack,pairs_cached=pairs,verify=False)
def search(tag,ks,log):
    q=t.load_table(f'inputs/{tag}.npz')[0]["angle_words"]
    for k in ks:
        x,y=t.ends(q,k)
        assert len(t.colbasis(t.mixes(t.dbits(x^y),16))[0])==30
        def add(row):
            row=dict(tag=tag,k=k,**row,resource=runtime89.peak())
            print(tag,k,row.get("ccx",row.get("failed")),row["opts"],row["seconds"],flush=True)
            with open(log,"a",encoding="utf8",newline="\n") as f:f.write(json.dumps(row)+"\n")
        best=999
        for param in [(77,128,8,18),(177,96,4,18),(89,128,8,18),(177,96,4,16)]:
            now=time.monotonic()
            try:pairs=solve(q,k,param)
            except (ValueError,AssertionError) as e:
                add(dict(opts=param,failed=repr(e),seconds=round(time.monotonic()-now,3)))
                continue
            for alt in ([(177,13,9,12),(377,13,8,21),(77,13,8,16)] if k==0 else [(77,13,2,16),(177,13,2,13),(377,14,2,16),(277,13,2,21)]):
                opts=param+alt
                try:
                    raw,st=emit(q,k,pairs,opts)
                    v=kmb77.verify_kmb_bidirectional(raw,1473,11,7,5,x,y,False)
                    assert v['ccx']==st['ccx'] and v['nq']<=128 and v['z_pow']==0
                    add(dict(opts=opts,ccx=st['ccx'],stats=st,proof=v,sha256=t.sha256(raw),seconds=round(time.monotonic()-now,3)))
                    best=min(best,st['ccx'])
                except (ValueError,AssertionError) as e:
                    add(dict(opts=opts,failed=repr(e),seconds=round(time.monotonic()-now,3)))
                if best<=(284 if not k else 273):break
                now=time.monotonic()
            if best<=(284 if not k else 274):break
        assert best<999,k
if __name__=='__main__':
    for tag in sys.argv[1:]:
        ks={'A':[2,3,5,7,11,13,1,9,0],'B':[1,2,3,6,9,12,0]}[tag]
        search(tag,ks,f'verify_logs/leaders_{tag}.jsonl')

