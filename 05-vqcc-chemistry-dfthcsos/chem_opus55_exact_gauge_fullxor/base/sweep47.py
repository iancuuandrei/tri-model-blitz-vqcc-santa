# SPDX-License-Identifier: Apache-2.0
"""Seed sweep of the C-4 coded runs. Each run is compiled as a whole so that
dead-word choices stay consistent along its delta chain."""
from reduced import *
import io, contextlib, shutil
RUNS={'a':[2,3,4],'b':[6],'c':[8,9,10],'d':[12,13,14]}
def one(run,seed,out):
    pack=dict(np.load('guarded.npz'))
    w=pack['angle_words'].copy();orig=w.copy()
    dead=deadmask(orig,pack['tree_edges'])
    tmp=Path(out)/f'tmp_{run}_{seed}';tmp.mkdir(parents=True,exist_ok=True)
    rows=[]
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        for k in RUNS[run]:
            dm=dead if (k+1 in CODED or k==14) else None
            rows.append(build_reduced(k,None,tmp,seed,w,dm))
    assert not np.any((orig!=w)&~dead)
    return rows,w,tmp
def main(run,start,stop,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    bestf=out/f'best_{run}.json'
    best=json.loads(bestf.read_text())['total'] if bestf.exists() else 10**9
    for seed in range(int(start),int(stop)):
        t=time.time()
        try:rows,w,tmp=one(run,seed,out)
        except Exception as e:
            print(run,seed,'fail',repr(e)[:80],flush=True);continue
        tot=sum(r['ccx'] for r in rows)
        print(run,seed,tot,[r['ccx'] for r in rows],round(time.time()-t,1),flush=True)
        if bestf.exists():best=json.loads(bestf.read_text())['total']
        if tot<best:
            dest=out/f'best_{run}';shutil.rmtree(dest,ignore_errors=True);tmp.rename(dest)
            pack=dict(np.load('guarded.npz'));pack['angle_words']=w
            np.savez(dest/'factor.npz',**pack)
            (dest/'report.json').write_text(json.dumps(rows,indent=2)+'\n')
            bestf.write_text(json.dumps(dict(total=tot,seed=seed,ccx=[r['ccx'] for r in rows]))+'\n')
            best=tot
        else:shutil.rmtree(tmp,ignore_errors=True)
if __name__=='__main__':main(*sys.argv[1:])
