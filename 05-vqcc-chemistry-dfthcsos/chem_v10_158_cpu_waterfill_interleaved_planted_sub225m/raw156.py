# SPDX-License-Identifier: Apache-2.0
from common150 import *
F=next(w.parent.glob("chem_v10_147_*"))
sys.path.insert(0,str(F))
import raw_check
from dfthcsos.verify import passes_accuracy
from dfthcsos.scoreinfra import reference as ref
assert g.sha256_file(ref.PACKAGED_FCIDUMP)=='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
if __name__=="__main__":
    files=sorted(Path('chem').glob('snap*.npz'))
    assert len(files)==8
    for folder in c.iterdir():
        if folder.is_dir():
            target=Path('chem')/('base_'+folder.name+'.npz')
            target.write_bytes((folder/'candidate.npz').read_bytes());files.append(target)
    raw_check.run(files)
    for path in files:
        row=json.loads(path.with_suffix('.raw.json').read_text())
        assert row['chemistry_pass']==bool(passes_accuracy(row['metrics']))
        if path.name.startswith('snap'):
            packed=json.loads(Path(str(path).replace('snap_','fit_')).with_suffix('.json').read_text())['post']
            for key in ['error_1','error_2']:assert abs(row['metrics'][key]-packed[key])<1e-11
    print('verified',len(files),g.peak_rss_bytes())

