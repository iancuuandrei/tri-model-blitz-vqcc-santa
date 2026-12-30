# SPDX-License-Identifier: Apache-2.0
"""Search for three independent covers, a common singleton fanout and a delayed low monomial."""
import os,sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import runtime89
if __name__=="__main__":
    runtime89.restrict(os.environ["ASTRA_NATIVE"])
import follower as f, table as t,kmb77
def emit(q,k,p,opts):
    return f.assemble(*t.ends(q,k),p,k,opts[-1],True,label='5+5+5 delayed'+(' joined' if opts[0] else ''))
def search(tag,log):
    q=t.load_table(f'inputs/{tag}.npz')[0]["angle_words"]
    for k in range(1,15):
        x,y=t.ends(q,k)
        X,idx,fan=f.coeffs(x,y)
        m=len(idx)
        if m==30:continue
        assert m=={'A':20,'B':22}[tag]
        now=time.monotonic()
        failures=[]
        for join,seed in [(1,89),(1,189),(0,89)]:
            try:head=f.front(X,fan,join,seed);break
            except ValueError as e:failures.append(str(e))
        else:raise ValueError(failures)
        best=999
        rows=[]
        for trial in range(891,901):
            last=f.group(X,f.G555[2],fan,{20:8,22:12}[m],trial)
            order=sorted(range(5),key=lambda j:sum((p[1]|p[2])>>j&1 for p in last["pairs"]))
            for j in order:
                if sum((p[1]|p[2])>>j&1 for p in last["pairs"])>38:continue
                gs=head+[dict(last,late=j)]
                for ss in (89,189,289,389,489,589,689,789):
                    opts=(join,seed,trial,j,ss)
                    try:
                        raw,st=emit(q,k,gs,opts)
                        v=kmb77.verify_kmb_bidirectional(raw,1473,11,7,5,x,y,False)
                        assert v['ccx']==st['ccx'] and v['nq']<=128 and v['z_pow']==0
                        rows.append(dict(opts=opts,ccx=st['ccx'],stats=st,proof=v,sha256=t.sha256(raw)))
                        best=min(best,st['ccx'])
                    except (ValueError,AssertionError) as e:
                        failures.append(repr(e))
                    if len(rows)>=2 and best<=({20:229,22:238}[m]-join):break
                if len(rows)>=2 and best<=({20:229,22:238}[m]-join):break
            if len(rows)>=2 and best<=({20:229,22:238}[m]-join):break
        row=dict(tag=tag,k=k,m=m,best=best,rows=rows,failures=failures,seconds=round(time.monotonic()-now,3),resource=runtime89.peak())
        print(tag,k,join,best,failures[:3],len(rows),row["seconds"],flush=True)
        with open(log,"a",encoding="utf8",newline="\n") as o:o.write(json.dumps(row)+"\n")
        assert best!=999
if __name__=='__main__':
    for tag in sys.argv[1:]:search(tag,f'verify_logs/followers_{tag}.jsonl')
