# SPDX-License-Identifier: Apache-2.0
import guard143 as g
g.setup_apache_paths()
import numpy as np,sys,json,shutil
from verify143 import verify_single_kmb, verify_family_64shot
from guard143 import WORK_DIR as root,sha256_file as sha,safe_dump_json as save
from pathlib import Path
import rss144
rss144.refresh()
name=sys.argv[1]
folder=root/'compiled'/name
sub=folder/'submission.npz'
rec=json.loads((root/'receipts'/(name+'.raw.json')).read_text())
assert rec['sha256']==sha(sub) and rec['chemistry_pass']
z=np.load(sub);q=z['angle_words']
assert np.array_equal(np.load(folder/'tree_edges.npy'),z['tree_edges'])
first=next(root.parent.glob('chem_v10_148_*'))/'release'
same=np.array_equal(np.load(first/'submission.npz')['angle_words'],q)
arr=[];rows=[]
cli=folder/'cli'
for k in range(15):
    file=f'angle_k_{k}.kmb'
    x=q[:,5*k-5:5*k] if k else np.zeros_like(q[:,:5])
    y=q[:,5*k:5*k+5]
    contenders=[]
    if same:contenders.append((first/file,'trajectory' if k else 'strict',None))
    if (cli/'compile_manifest.json').exists():
        m=json.loads((cli/'compile_manifest.json').read_text())['records'][k]
        if not same or m['meta']['expected_one_way']<json.loads((next(root.parent.glob('chem_v10_144_*'))/f'compiled/11_127_35_H1/loader_{k}.json').read_text())['chosen']['expected_one_way']-(3 if not k else 0):
            contenders.append((cli/file,m['mode'],m['meta'].get('zero_rels')))
    assert contenders
    choices=[]
    for src,mode,rel in contenders:
        b=src.read_bytes()
        v=verify_single_kmb(b,x,y,mode=mode,zero_rels=rel,salt='149-B'+str(k),repeats=16)
        assert v['verified'] and v['qubits']<=128 and v['mutations_rejected']>=11 and all(v[a]==0 for a in ('z_pow','word_errors','phase_errors','scratch_errors','selection_errors'))
        choices.append((v['expected_one_way'],str(src),b,v))
    _,source,b,v=min(choices)
    arr.append(b);rows.append(dict(k=k,source=source,verify=v))
    (folder/file).write_bytes(b)
    print(k,v['mutations_rejected'],v['qubits'],source,flush=True)
proof=verify_family_64shot(arr,q,j=5,salt_prefix='V149-FAM',repeats=16,sub_npz=sub,tree_edges=folder/'tree_edges.npy')
assert proof['verified'] and proof['n_loaders']==15 and proof['shots_per_addr_per_dir']==64 and proof['max_qubits']<=128 and all(proof[a]==0 for a in ('z_pow','word_errors','phase_errors','scratch_errors','selection_errors'))
save(root/'receipts'/(name+'.compiled.json'),dict(name=name,raw_sha=sha(sub),family=proof,loaders=rows,peak_rss=g.peak_rss_bytes()))
print('verified',proof['expected_one_way_pass'],flush=True)
