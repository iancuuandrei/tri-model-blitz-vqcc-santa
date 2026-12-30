# SPDX-License-Identifier: Apache-2.0
"""Create raw replay list and select certified exports only after numerical replay."""
from common import *
import shutil
def shortlist():
    paths=[]
    for f in sorted(Path('checks').glob('*.json')):
        d=json.loads(f.read_text())
        assert d['sha256']==sha(f.with_suffix('.npz'))
        if d['name'].endswith('_refit') or d['name'] in ('grid98','import100','bridge13','bridge8') or (max(d['e1_mHa'],d['e2_mHa'])<=20 and d['lambda_eff']<47):
            paths.append(str(f.with_suffix('.npz')))
    for name in ['prefix16','prefix20','seven16','five16','four16','full10','chain8','chain9','chain10']:
        rows=[json.loads(f.read_text()) for f in Path('checks').glob(name+'*.json')]
        if not rows:continue
        row=min(rows,key=lambda a:max(a['e1_mHa'],a['e2_mHa']))
        paths.append(str(Path('checks')/(row['name']+'.npz')))
    save('shortlist.json',sorted(set(paths)))
def choose():
    rows=json.loads(Path('replay_words.json').read_text())
    assert set(r['file'] for r in rows['checks'])==set(json.loads(Path('shortlist.json').read_text()))
    chosen={}
    promote=[]
    for r in rows['checks']:
        if not r['strict_pass']:continue
        key=r['sha256']
        m=r['metrics']
        if key not in chosen or m['lambda_eff']<chosen[key]['metrics']['lambda_eff']:
            chosen[key]=r
    for r in chosen.values():
        src=Path(r['file'])
        dest=Path('exports')/src.name
        assert sha(src)==r['sha256']
        shutil.copyfile(src,dest)
        assert sha(dest)==r['sha256']
        promote.append(dict(r,file=str(dest)))
    save('raw_replay.json',dict(inputs=rows['pins'],checks=promote,method='Independent, unmodified evaluate_dfthc_angle_words. Byte-identical promotion after CPU-only replay.'))
    import audit111
    audit111.main()
    save('results.json',dict(exports={Path(v['file']).stem:v for v in promote}))
    import verify_handoff
    verify_handoff.main()
if __name__=='__main__':
    if sys.argv[1]=='list':shortlist()
    elif sys.argv[1]=='select':choose()
    else:raise ValueError(sys.argv[1])



