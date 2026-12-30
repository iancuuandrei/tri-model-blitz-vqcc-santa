# SPDX-License-Identifier: Apache-2.0
"""Match every exported file to the winning native, raw and official receipts."""
from pathlib import Path
import hashlib,shutil,json,zipfile
from working_set import limit_rss
limit_rss(180)
from report144 import h,load,BASE
r=load('receipts/best.json')
tag=r['name']
v=load('receipts/'+tag+'.official.json')
assert v['score']==r['score']<BASE and v['status']=='PASS'
folder=Path('compiled')/tag
assert h(folder/'best.zip')==r['sha256']
assert h('best.zip')==r['sha256']
with zipfile.ZipFile('best.zip') as ar:
 assert ar.testzip() is None and len(ar.namelist())==len(set(ar.namelist()))==19
 assert set(ar.namelist())=={'LICENSE','NOTICE','submission.npz','tree_edges.npy'}|{f'angle_k_{k}.kmb' for k in range(15)}
 for n in ar.namelist():
    assert hashlib.sha256(ar.read(n)).hexdigest()==r['members'][n]
    if n in ('LICENSE','NOTICE'):continue
    dest=Path('lower.npz' if n=='submission.npz' else n)
    assert h(folder/n)==r['members'][n]
    if not dest.exists() or h(dest)!=h(folder/n):shutil.copyfile(folder/n,dest)
shutil.copyfile('receipts/'+tag+'.official.json','official.json')
print('VERIFIED',tag,r['score'],r['sha256'])
