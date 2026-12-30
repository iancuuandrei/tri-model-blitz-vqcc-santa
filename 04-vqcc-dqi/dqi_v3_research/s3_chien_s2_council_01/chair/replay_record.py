# SPDX-License-Identifier: Apache-2.0
"""Record matching results after -Members, omitting only measurements of wall time and memory."""
import hashlib,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
timing=('elapsed_s','runtime_s','elapsed_seconds','peak_RSS_bytes')
def norm(o):
    if isinstance(o,list):return [norm(v) for v in o]
    if isinstance(o,dict):
        if 'peak_RSS_bytes' in o:assert 0<o['peak_RSS_bytes']<400_000_000
        return {k:norm(v) for k,v in o.items() if k not in timing}
    return o
def digest(path):
    data=json.dumps(norm(read(path)),sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()
summary=read(root/'RESULTS.json')['VERIFIED']
rerun=root/'tmp'/'replayed'
matches={}
for key,f in summary['receipt_files'].items():
    file=root/f
    matches[f]=digest(file)
    assert matches[f]==digest(rerun/file.name),f
for tag,row in summary['members'].items():
    f=row['receipt']
    file=root/f
    assert hashlib.sha256(file.read_bytes()).hexdigest()==row['receipt_sha256']
    matches[f]=digest(file)
    assert matches[f]==digest(rerun/f),f
assert len(matches)==18
record=dict(VERIFIED=dict(chair=10,members=8,matched=18,excluded_fields=list(timing),canonical_sha256=matches),
        scope="CPU research replay only. No official or native run, no score.")
dest=root/'REPLAY.json'
if '--record' in sys.argv:dest.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding="utf-8")
else:assert read(dest)==record
print('VERIFIED deterministic receipt comparisons',len(matches))
