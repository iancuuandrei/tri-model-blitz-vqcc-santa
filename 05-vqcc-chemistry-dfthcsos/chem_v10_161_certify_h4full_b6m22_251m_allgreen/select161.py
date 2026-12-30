# SPDX-License-Identifier: Apache-2.0
from run161 import *
import zipfile
base=json.loads(Path('verify_logs/raw_input.json').read_text())
f=Path('inputs/polished.npz')
if f.exists():
    selected=raw(f)
    assert selected['PASS'] and selected['gap_in_domain'] and selected['E_gap']>=3.914904
    assert max(selected['error_1'],selected['error_2'])<=.019995
    assert selected['lambda_eff']<base['lambda_eff']
    assert selected['angle_sha256']==base['angle_sha256'] and selected['tree_sha256']==base['tree_sha256']
    with zipfile.ZipFile(source) as a,zipfile.ZipFile(f) as b:
        changed=[key for key in a.namelist() if a.read(key)!=b.read(key)]
    assert set(changed)=={'W.npy','H2_I.npy'}
    selected.update(changed_npy=changed,original_sha256=base['sha256'])
else:
    selected=base
    selected.update(changed_npy=[],original_sha256=base['sha256'])
g.safe_dump_json('verify_logs/selected.json',selected)
