# SPDX-License-Identifier: Apache-2.0
import guard143 as g
g.setup_apache_paths()
from pathlib import Path
import numpy as np,sys,json,shutil,subprocess,zipfile
P=g.WORK_DIR
def finalize(name,variant,base):
    src=P.parent/'exports'/(name+'.npz');src0=P.parent/'exports'/(base+'.npz')
    r=json.loads((P.parent/'receipts'/(name+'.raw.json')).read_text())
    assert r['sha256']==g.sha256_file(src) and r['chemistry_pass']
    assert all(np.array_equal(np.load(src)[k],np.load(src0)[k]) for k in ('angle_words','tree_edges'))
    label=name+'_'+variant
    folder=P/'compiled'/label;folder.mkdir(exist_ok=True,parents=True)
    (P/'receipts').mkdir(exist_ok=True)
    shutil.copyfile(src,folder/'submission.npz')
    (folder/'tree_edges.npy').write_bytes(zipfile.ZipFile(src).read('tree_edges.npy'))
    g.safe_dump_json(P/'receipts'/(label+'.raw.json'),dict(r,name=label))
    total=0.
    for k in range(15):
        d=P/'pool'/base/(variant if not k else '0')
        data=json.loads((d/f'loader_{k}.json').read_text())
        assert data['src']==g.sha256_file(src0) and data['verify']['sha256']==g.sha256_file(d/data['kmb'])
        data.update(compilation_src=data['src'],src=r['sha256'],checked_identical_words_and_edges=True)
        g.safe_dump_json(folder/f'loader_{k}.json',data)
        shutil.copyfile(d/data['kmb'],folder/data['kmb'])
        total+=data['chosen']['expected_one_way']
    print(label,total,'peak',g.peak_rss_bytes(),flush=True)
    for args in [['compile144.py',label,'family'],['faults144.py',label],['official144.py',label]]:
        subprocess.run([sys.executable,'-B','-u',*args],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    result=json.loads((P/'receipts'/(label+'.official.json')).read_text())
    if result['score']<255563837.89:
        best=json.loads((P/'receipts'/'best.json').read_text())
        shutil.copyfile(P/'best.zip',P.parent/'best.zip')
        shutil.copyfile(P/'receipts'/(best['name']+'.official.json'),P.parent/'official.json')
        assert g.sha256_file(P.parent/'best.zip')==best['sha256']
if __name__=='__main__':finalize(*sys.argv[1:])
