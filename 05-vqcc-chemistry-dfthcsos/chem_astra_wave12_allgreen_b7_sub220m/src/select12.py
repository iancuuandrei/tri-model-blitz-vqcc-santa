# SPDX-License-Identifier: Apache-2.0
"""Promote an already generated, proved submission. No alterations to payloads."""
from pathlib import Path
import shutil,json,sys
from audit12 import inspect,digest
def select(src):
    root=Path.cwd()
    rec=inspect(root,src,False)
    assert rec['mode']=='seq'
    assert not any((root/('best'+ext)).exists() for ext in ('','.zip','.compile.json','.proof.json'))
    (root/'best').mkdir()
    for f in rec['members']:shutil.copyfile(root/src/f,root/'best'/f)
    for ext in ('.zip','.compile.json','.proof.json'):
        shutil.copyfile(root/(src+ext),root/('best'+ext))
    assert inspect(root,'best',False)==rec
    d={'selected':src,'zip':rec['zip']}
    if src=='top13':
        for name in ['candidate13','b13']:
            comp=inspect(root,name,False)
            assert comp['params']!=rec['params']
            assert all(rec['members'][k]==v for k,v in comp['members'].items() if k.endswith('.kmb'))
            d[name+'_KMB_matches']=len(comp['members'])-1
    Path('selection12.json').write_text(json.dumps(d,indent=2))
    print(d)
if __name__=='__main__':select(sys.argv[1])
