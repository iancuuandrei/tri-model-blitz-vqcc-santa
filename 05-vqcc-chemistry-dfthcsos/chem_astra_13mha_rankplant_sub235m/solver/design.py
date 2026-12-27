# SPDX-License-Identifier: Apache-2.0
"""Generate plans exclusively from a measured signed chart. Local 4+7 basis."""
from mixed import *
import hashlib

def design(source,folder):
    with np.load(source) as d:
        w=d['angle_words'].astype(np.int64)
        tree=d['tree_edges']
    assert w.shape==(1219,75) and np.all(w>>6==((w>>5)&1))
    dest=Path(folder)
    dest.mkdir(exist_ok=True)
    dm=deadmask(w,tree)
    cache=Cache()
    rows=[]
    for k in range(15):
        # A dead word edit can modify the following block's mixed rank.
        # The primary search holds the exact numerical table fixed.
        trial=dest/f'angle_k_{k}.plan'
        stats,words_out=synth(cache,w,np.zeros_like(dm),k,trial,Random(9871+1009*k),effort=3)
        assert np.array_equal(words_out,w[:,5*k:5*k+5])
        stats.update(sha256=hashlib.sha256(trial.read_bytes()).hexdigest())
        rows.append(stats)
        print(k,stats['rank'],stats['ccx'],[g['products'] for g in stats['groups']],flush=True)
        (dest/'progress.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('cost',sum(x['ccx'] for x in rows),'rank',sum(x['rank'] for x in rows),flush=True)
if __name__=='__main__':design(*sys.argv[1:])
