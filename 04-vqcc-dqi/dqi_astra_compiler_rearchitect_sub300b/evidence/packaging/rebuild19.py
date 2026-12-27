# SPDX-License-Identifier: Apache-2.0
"""Check streams independently, including end of file, and compare the build ledgers."""
import json,hashlib,zipfile,os
from pathlib import Path
src=Path('nin')
ind=Path('ind')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
summary=dict(source_sha256=sha(Path('nin-source.zip')))
with zipfile.ZipFile('nin-source.zip') as z:
 assert z.testzip() is None
 for name in z.namelist():
    assert name.rsplit('.',1)[-1] not in ('kmb','kmx','dll','bin','pyd','exe','so')
    assert z.read(name)==(ind/name).read_bytes()
 assert len(z.namelist())==528
a=src/'dqi.kmb'
b=ind/'dqi.kmb'
assert not os.path.samefile(a,b)
n=0
with a.open('rb')as x,b.open('rb')as y:
 while True:
    c=x.read(1<<20)
    assert c==y.read(1<<20)
    if not c:break
    n+=len(c)
report=json.loads((ind/'expected.json').read_text())
assert sha(a)==sha(b)==report['sha256']
assert n==600576000 and report['static_T']==327469 and report['ops']==67835041 and report['Q']==889
summary.update(byte_equal=True,bytes_compared=n,distinct_build_files=True,**report)
for name in ['stack/full.resources.json','stack/local/jet.resources.json','stack/local/retained.resources.json','stack/local/merged.resources.json','dqi.resources.json','stack/calls.json','stack/path_order.json','receipts/cache11/certified.json']:
 a,b=src/name,ind/name
 assert a.read_bytes()==b.read_bytes(),name
 summary[name]=sha(b)
calls=json.loads((ind/'stack/multipliers.json').read_text())
assert sum(calls.values())==3107
from collections import Counter
c=Counter()
for n,k in calls.items():
 args=n.split()
 c[(args[1],args[2],args[3],args[4])]+=k
print(c)
print(summary)
Path('receipts/rebuild19.json').write_text(json.dumps(summary,indent=2))
