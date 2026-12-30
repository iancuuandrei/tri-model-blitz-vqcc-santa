# SPDX-License-Identifier: Apache-2.0
"""Second pass over all frozen gate traces, checking trace-byte hashes and public truth tables."""
from trace80 import *
from cost80 import csvwrite
def run():
    t=time.monotonic();rows=[];counts={}
    for f in sorted(Path('proof').glob('*.json.gz')):
        r=recheck(f);key=f.name.split('_')[0]
        if key.isdigit():key='projected'
        counts[key]=counts.get(key,0)+1
        rows.append(dict(file=f.as_posix(),sha256=sha(f),**r))
        if len(rows)%100==0:print(len(rows),round(time.monotonic()-t,1),rss(),flush=True)
    csvwrite('results/trace_manifest.csv',rows)
    save('results/replay.json',dict(counts=counts,total=len(rows),peak=check(),nq=max(r['nq'] for r in rows),
         **{k:sum(r[k] for r in rows) for k in ['ccx','hmr','gates','checked','killed','mutations']}))
if __name__=='__main__':run()
