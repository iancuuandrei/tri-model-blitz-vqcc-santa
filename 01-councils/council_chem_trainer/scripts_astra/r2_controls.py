"""S2 follow-ups. A second regularized checkpoint and the same 20% structural pattern used in the full tables."""
import r2_showdown as arena
from r2_showdown import *
base=arena.dc_plan
def pattern(a,w,frac,rngseed=2033):
    if frac!='structure':return base(a,w,frac,rngseed)
    k=np.ones(a.shape,dtype=int);k[:,::5]=2
    raw=Zmd.tied_response_and_stiffness(a,w,edges)[-2]
    return 1<<k,np.zeros_like(k),k.sum()/a.size/6,(raw*((1<<k)**2-1)).sum()/raw.sum()
arena.dc_plan=pattern
def runs(stem,jobs):
    out=[]
    for kind,frac,cp in jobs:
        label=stem+'_'+kind+'_'+str(frac)
        row=trial(label,kind,frac,40,cp)
        out.append(row)
        print(label,row['head_cpu'],row['base']['e'],row.get('polish',{}).get('e'),row['eps'],peak(),flush=True)
        save('r2_'+stem+'.json',dict(trials=out,peak=peak()))
if __name__=='__main__':
    runs('check',[(m,0,'0.003') for m in ['periodic','shl40','m5']])
    runs('extra',[(m,p,'0.01') for m,p in [('shl40',.17),('shl40',.25),('shl40','structure'),('m5','structure')]])
