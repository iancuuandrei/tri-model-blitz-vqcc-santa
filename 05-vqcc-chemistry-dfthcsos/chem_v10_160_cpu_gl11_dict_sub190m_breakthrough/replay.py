# SPDX-License-Identifier: Apache-2.0
from start import *
from raw156 import raw_check,passes_accuracy
import shutil
cap()
def replay():
    files=[]
    for n in ('37','35'):
        src=old/f'chem/base_11_127_{n}.npz';dst=Path('chem')/src.name
        if not dst.exists():shutil.copyfile(src,dst)
        assert g.sha256_file(src)==g.sha256_file(dst)
        files.append(dst)
    for label in ('C_','B_','deep_','opt_','coupled_'):files.extend(sorted(Path('chem').glob(label+'*.npz')))
    todo=[p for p in files if not p.with_suffix('.raw.json').exists()]
    if todo:raw_check.run(todo)
    for p in files:
        r=json.loads(p.with_suffix('.raw.json').read_text())
        assert g.sha256_file(p)==r['sha256']
        assert r['chemistry_pass']==bool(passes_accuracy(r['metrics']))
        if p.with_suffix('.json').exists():
            expected=json.loads(p.with_suffix('.json').read_text())['post']
            for k in ('error_1','error_2','lambda_eff'): assert abs(expected[k]-r['metrics'][k])<1e-8
    print('raw checked',len(files),cap())
if __name__=='__main__':replay()

