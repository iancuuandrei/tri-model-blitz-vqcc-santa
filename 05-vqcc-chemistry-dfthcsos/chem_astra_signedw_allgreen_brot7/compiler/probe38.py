# SPDX-License-Identifier: Apache-2.0
"""Rank constraints on the 3+8 split, including dead coordinates.
The projected test only counts linear restrictions invariant under all
edits to the low bits 2..5 and the coupled sign on the dead cells."""
from linear import *
from relation import data
from archive import dump
import subprocess
def run(path,folder,tries=3):
    d=np.load(path);w=d['angle_words'];dead=deadmask(w,d['tree_edges'])
    root=Path(folder);root.mkdir(exist_ok=True)
    reports=[]
    for k in (0,1,5,7,11):
        rows,src=data(k,w)
        U=(1<<151)-1
        high=[sum(((j>>b)&1)<<(j-1)for j in range(1,152))for b in range(8)]
        full=[sum(((r>>i)&1)<<j for j,r in enumerate(rows[:-1]))for i in range(210)]
        base=span(high+full)
        frozen=[]
        for j in range(30):
            m=j//6
            possible=dead[:,5*k+m].copy()
            if k:possible|=dead[:,5*k+m-5]
            for i in range(7):
                if j%6>=2 and any(possible[q] for q in range(1216) if q%8 in (0,i+1)):continue
                frozen.append(full[7*j+i])
        rank_min=len(span(frozen+high))-len(span(high))
        result=subprocess.run([str(Path('dual38.exe').resolve()),str(tries),'20','14',str(433+53*k)],input=src,stdout=subprocess.PIPE,check=True)
        stats=[]
        for line in result.stdout.splitlines():
            col=list(map(int,line.split()))
            stats.append(col[:8])
        r=dict(k=k,mixed_rank=len(span(rows[:-1])),high_nonlinear_rank=len(base)-len(span(high)),fixed_lower_bound=rank_min,
               counts_d14_through_d20=[x[1:]for x in stats],best_pairs_d20=max(x[7]for x in stats))
        reports.append(r);print(r,flush=True)
    dump(root/'results.json',reports)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))