# SPDX-License-Identifier: Apache-2.0
"""Validate the Schur index and place the optimizing plans directly alongside each summary."""
from summary import *
data=read('waterfill_analysis.json')
for key,z in data.items():
    if 'file' not in z:continue
    assert g.sha256_file(z['file'])==z['sha']
    src=read(z['file'])
    z.update(tree=src['tree'],source_sha=src['source'])
    for title,tab in z['layouts'].items():
        for label,metric in tab.items():
            for which in ['best','profiles','extreme','interleaved','mild']:
                entry=metric[which]
                trial=src['layouts'][title][entry['tag']]
                entry.update(order=trial['order'],p=trial['p'][-len(LAY[title]):])
                assert entry['ratio']==trial[label.split('_')[0]]
    if not key.endswith('_maxleaf'):
        z['source_e2_mHa']=float(np.load(old/'chem'/('relax_'+key[:9]+'.npz'))['ec']) if key.endswith('continuous') else read('chem/base_'+key[:9]+'.raw.json')['metrics']['error_2']*1e3
g.safe_dump_json('waterfill_analysis.json',data)
print('Index checked',g.peak_rss_bytes())

