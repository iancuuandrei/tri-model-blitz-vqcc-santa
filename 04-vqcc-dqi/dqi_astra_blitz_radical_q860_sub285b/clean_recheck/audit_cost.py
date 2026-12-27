# SPDX-License-Identifier: Apache-2.0
"""Local diagnostic. The replay has no quantum data path and never writes an input file."""
import json,sys,types,hashlib,os
from pathlib import Path
w=Path(__file__).resolve().parent
os.chdir(w)
repo=w.parents[2]/'00-alphaevolve-arena/research/sota_repos'
sys.path.insert(0,str(w/'vendor'))
import qhdl_kmb as K
import qhdl_edit as ED
import account,portable_profile as cp
p=w.parent/'dqi_neon_elliptic_sub300b/v1_certified_310.896b'
k=p/'dqi_wave3_v1_q889.kmb'
r=k.with_suffix('.resources.json')
def load(p):return json.loads(Path(p).read_text())
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
sys.modules['post']=types.SimpleNamespace(K=K,ED=ED,digest=sha)
account.inputs=lambda name:(k,load(r),None)
out=w/'control_only'
if not (out/'model.json').exists():account.compile_counts('original',out)
table=cp.replay('control_only',r,p/'receipts/official-0.json')
assert table['digest']==load(w/'wave3.json')['sha256']
(w/'charged.json').write_text(json.dumps(table,indent=2))
for item in table['table']:print(item['stage'],item['static'],item['charged'])