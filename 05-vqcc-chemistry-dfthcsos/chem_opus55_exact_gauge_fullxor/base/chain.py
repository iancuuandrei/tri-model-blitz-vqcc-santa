# SPDX-License-Identifier: Apache-2.0
"""Sequential compilation with consistent dead-word choices across the delta chain."""
from reduced import *
def run(dest,seed):
    dest=Path(dest);dest.mkdir(exist_ok=True)
    pack=dict(np.load('guarded.npz'))
    w=pack['angle_words']
    original=w.copy()
    dead=deadmask(w,pack['tree_edges'])
    stats=[]
    start=time.time()
    for k in CODED:
        dm=dead if (k+1 in CODED or k==14) else None
        row=build_reduced(k,None,dest,seed,w,dm)
        stats.append(row)
        print(k,row['ccx'],round(time.time()-start,1),flush=True)
        assert not np.any((original!=w)&~dead)
        (dest/'report.json').write_text(json.dumps(stats,indent=2)+'\n')
        np.savez(dest/'factor.npz',**pack)
    print('total',sum(t['ccx'] for t in stats))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
