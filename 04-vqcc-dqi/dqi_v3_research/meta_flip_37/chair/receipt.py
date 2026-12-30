# SPDX-License-Identifier: Apache-2.0
"""Integrity receipt for the static preflight material, excluding ongoing state and logs."""
import hashlib,sys, json,psutil
from pathlib import Path
from datetime import datetime
import itertools
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
root=Path(__file__).resolve().parents[1]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
dest=root/'PROOFS.sha256'
files=[]
for sub in ('src','chair','seeds'):
    files.extend(f for f in (root/sub).iterdir()if f.is_file()and 'discovered' not in f.name)
for f in root.iterdir():
    if f.is_file()and f.suffix in ('.md','.py','.ps1','.html','.cpp','.exe')and f.stem not in ('aug','portfolio'):files.append(f)
for fn in ['transport.json','transport_check.json','expanded_census.json','lift_manifest.json','universal_bank.dat','universal_terms.json','distance.json','planes_check.json','exceptions.json','bank_check.json','bit_proof.json','augb_build.json','cosets_build.json','relative_build.json']:
    files.append(root/'results'/fn)
for f in ('augb','cosets','relative'):
    q=json.loads((root/'results'/(f+'_build.json')).read_bytes())
    assert q['sha256']==sha(root/(f+'.exe')) and q['cpp_sha256']==sha(root/(f+'.cpp'))
r=json.loads((root/'results/distance.json').read_text())
e=json.loads((root/'results/exceptions.json').read_text())
assert len(e)==2 and r['exceptional_inputs']==[x['input']for x in e]
assert all(len(t['intersection'])==7 and all(v==3 for _,v in t['intersection']) for t in e)
assert r['floors']==dict((str(k),v)for k,v in enumerate(r['floors'].values()))
# Check all finite cardinality bounds cited in the local theorem.
F=lambda k:r['floors'][str(k)]
for m in range(1,7):
    assert F(m-m.bit_length())<=m
    if m<6:assert F(m-m.bit_length())<m
assert all(F(m-3)<=m for m in range(3,8))
s=''.join(sha(f)+'  '+f.relative_to(root).as_posix()+'\n' for f in sorted(files))
if '--make' in sys.argv:
    with dest.open('x',encoding='utf-8',newline='\n')as f:f.write(s)
assert dest.read_text()==s
print('VERIFIED',len(files),'SHA256 entries',sha(dest))
