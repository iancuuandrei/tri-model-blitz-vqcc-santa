# SPDX-License-Identifier: Apache-2.0
"""Validate the replay, links, baseline and source, then seal local evidence."""
import re, json, os, hashlib
from pathlib import Path
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
root=Path(__file__).resolve().parents[1]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for m in ['RESULTS.md','council/chair/S3.md','council/chair/RETUR.md']:
    doc=root/m
    for link in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding="utf-8")):
        if not link.startswith('https:'):assert (doc.parent/link).is_file(),link
for path,h in json.loads((root/"audit/intake.json").read_text(encoding="utf-8"))['files'].items():
    assert sha(root.parents[2]/path)==h,path
src=root/'source76';orig=set()
for line in (src/'SOURCES.sha256').read_text(encoding="utf-8").splitlines():
    d,p=line.split(maxsplit=1)
    assert sha(src/p)==d
    orig.add((src/p).resolve())
assert len(orig)==559 and len([p for p in src.rglob('*') if p.is_file()])==560
rows=[json.loads(s) for s in (root/'tests/latest.jsonl').read_text(encoding="utf-8").splitlines()]
assert len(rows)==len(set(z['path'] for z in rows))==12
for z in rows:
    assert z['status']=='PASS' and sha(root/z['path'])==z['sha256']
    assert z['peak_RSS_bytes']<400_000_000 and len(z['cpu_affinity'])==1
assert not list(root.rglob('*.kmb'))
for f in root.rglob('*.py'):
    if not f.is_relative_to(src):
        assert 'SPDX-License-Identifier: Apache-2.0' in f.read_text(encoding="utf-8-sig"),f
print("Manifest, refs, links and measurements PASS",len(rows),max(z['peak_RSS_bytes'] for z in rows))
out=root/"RESEARCH.sha256"
files=sorted(p for p in root.rglob('*') if p.is_file() and p!=out and not p.is_relative_to(src) and not p.is_relative_to(root/'tmp'))
out.write_text(''.join(f'{sha(p)}  {p.relative_to(root).as_posix()}\n' for p in files),encoding="utf-8")
print("Research files",len(files),sha(out))
