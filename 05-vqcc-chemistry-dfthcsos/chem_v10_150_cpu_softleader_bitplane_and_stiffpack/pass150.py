# SPDX-License-Identifier: Apache-2.0
from common150 import *
from dfthcsos import verify as official
import shutil
folder=w/'rank26_demo'
folder.mkdir(exist_ok=True)
src=w/'chem/tune_mix_top_11_26.npz'
f=dict(np.load(src))
z=f['angle_words']
shutil.copyfile(src,folder/'submission.npz')
np.save(folder/'tree_edges.npy',f['tree_edges'])
allk=[]
for i in range(15):
 tag=f'full_1473_{i}_143' if i!=11 else 'act_mix_top_11_26'
 fx=np.load(f'fixtures/{tag}.npz')
 assert np.array_equal(fx['nxt'],z[:,5*i:5*i+5])
 assert np.array_equal(fx['prev'],z[:,5*i-5:5*i] if i else np.zeros((len(z),5),'u1'))
 shutil.copyfile(f'kmb/{tag}.kmb',folder/f'angle_k_{i}.kmb')
 allk.append(json.load(open(f'proofs/{tag}.json'))['verify']['expected_one_way'])
print(allk,sum(allk),flush=True)
d=official.verify(folder,shots_per_address=64,salt='150-mix-top-11')
assert d['status']=='PASS'
print(d,g.peak_rss_bytes(),flush=True)
g.safe_dump_json('family_150.json',dict(official=d,components=allk,peak=g.peak_rss_bytes(),npz_sha=g.sha256_file(src)))
