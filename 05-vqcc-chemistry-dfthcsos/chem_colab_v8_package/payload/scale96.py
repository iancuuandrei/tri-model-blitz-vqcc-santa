# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Scale recovered tables with unchanged angles and select by the original CPU reader."""
from polish96 import *
from surface96 import derive
def promote(source,dest):
    checkenv()
    source=Path(source).resolve();dest=Path(dest).resolve()
    assert source.is_relative_to(HERE) and dest.is_relative_to(HERE)
    prev=json.loads(source.with_suffix('.cpu.json').read_text())
    assert prev['passes'] and prev['sha256']==digest(source)
    raw=Raw();inp=load()
    z=dict(np.load(source));raw.e=z['tree_edges']
    cfg=json.loads((source.parent/'config.json').read_text())
    q=z['angle_words'];pure(q);derive(q,cfg['chains'])
    dest.mkdir(parents=True,exist_ok=True)
    savejson(dest/'config.json',cfg)
    savejson(dest/'selected_partition.json',cfg['chains'])
    shutil.copyfile(source,dest/'unscaled.npz')
    folder=dest/'scale';folder.mkdir(exist_ok=True)
    choices=[dest/'unscaled.npz']+list(map(Path,Copies(raw,z).optimize(folder)))
    records={}
    for p in choices:
        rr=table(p,inp)
        assert np.array_equal(q,np.load(p)['angle_words'])
        savejson(p.with_suffix('.cpu.json'),rr)
        records[str(p.relative_to(dest).with_suffix('')).replace('\\','/')]=rr
    name=min(records,key=lambda k:select_key(records[k]));v=records[name]
    shutil.copyfile(dest/(name+'.npz'),dest/'result.npz')
    verify_partition(q,cfg['chains'])
    check=table(dest/'result.npz',inp)
    assert check['sha256']==v['sha256'] and check['passes']
    savejson(dest/'result.cpu.json',check)
    savejson(dest/'report.json',dict(selected=name,configuration=digest(dest/'config.json'),process=cpu_info(),
        parent=str(source.relative_to(HERE)),measurements={k:dict(passes=z['passes'],sha256=z['sha256'],official=z['official']) for k,z in records.items()}))
    info('selected',name,check['official'])
if __name__=='__main__':promote(*sys.argv[1:])

