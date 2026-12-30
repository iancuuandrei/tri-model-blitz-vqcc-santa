# SPDX-License-Identifier: Apache-2.0
"""Merge the initial replay with later anchored transition replays. Verify every hash."""
from trace80 import *
from cost80 import csvwrite
import csv
rows=list(csv.DictReader(open('results/trace_manifest.csv')))
existing={r['file'] for r in rows}
assert all(sha(r['file'])==r['sha256'] for r in rows)
for f in sorted(Path('proof').glob('*.json.gz')):
    if f.as_posix() in existing:continue
    r=recheck(f);rows.append(dict(file=f.as_posix(),sha256=sha(f),**r))
assert len(rows)==len(set(r['file'] for r in rows))==len(list(Path('proof').glob('*.json.gz')))
totals={k:sum(int(r[k]) for r in rows) for k in ['ccx','hmr','gates','checked','killed','mutations']}
assert totals['killed']==totals['mutations']==6*len(rows)
nq=max(int(r['nq']) for r in rows)
assert nq<=128
csvwrite('results/all_traces.csv',rows)
v=dict(peak=check(),nq=nq,total=len(rows),**totals);save('results/all_replays.json',v)
print(v)
