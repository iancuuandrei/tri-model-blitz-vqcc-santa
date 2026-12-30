# SPDX-License-Identifier: Apache-2.0
from common150 import *
from dfthcsos.scoreinfra import circuits as official
circs=official.load_circuits(b/'release')
print('loaded',len(circs),g.peak_rss_bytes())
z=np.load(b/'release/submission.npz')['angle_words']
assert g.sha256_bytes(z.tobytes())==json.load(open(b/'verify_logs/summary.json'))['angle_word_sha256']
checks=[]
for i in range(4):
 seed=official.initial_seed(g.sha256_file(b/'release/best.zip'),f'v150-{i}')
 q,layout,cc=official.recover_words_from_circuits(circs,num_vectors=1473,num_angles=75,shots_per_address=16,seed=seed)
 assert np.array_equal(q,z) and cc==7192
 checks.append(dict(seed=str(seed),mean_both=cc,shots=1473*16))
 print(i,cc,g.peak_rss_bytes())
g.safe_dump_json('family_148.json',dict(sha=g.sha256_bytes(z.tobytes()),checks=checks,errors=0,peak=g.peak_rss_bytes()))
