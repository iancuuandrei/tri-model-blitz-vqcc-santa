# SPDX-License-Identifier: Apache-2.0
"""Finalize an already officially admitted row set, check the literal transfer file."""
from refine import *
from audit import full
def export(tag,path,ref0):
    q,w,o,t,one,meta=from_screen(tag)
    src=Path('screen/'+str(tag)+'.npz')
    receipt=json.loads(src.with_suffix('.official.json').read_text())
    assert sha(src)==receipt['sha256'] and receipt['passed']
    q=np.vstack((one,q))
    check(q,meta['plans'],0)
    d=materialize(q,w,o,t)
    if Path(path).exists():assert all(np.array_equal(v,load(path)[k]) for k,v in d.items())
    else:np.savez(path,**d)
    r=evaluate(load(path),ref0)
    assert r['passed'] and abs(r['metrics']['error_2']-receipt['metrics']['error_2'])<1.e-13
    r.update(archive=path,sha256=sha(path),pins=pins)
    dump(Path(path).with_suffix('.official.json'),r)
    dump(Path(path).with_suffix('.constraints.json'),dict(source=files[meta.get("src",0)],source_sha256=sha(files[meta.get("src",0)]),
        source_screen=tag,sha256=r['sha256'],row1_role="Newly fitted one-body rows permuted before code projection",**meta))
    print(path,encode(r),flush=True)
    full(path)
if __name__=="__main__":
    raw0=reference()
    for arg in sys.argv[1:]:
        tag,path=arg.split('=')
        export(tag,path,raw0)