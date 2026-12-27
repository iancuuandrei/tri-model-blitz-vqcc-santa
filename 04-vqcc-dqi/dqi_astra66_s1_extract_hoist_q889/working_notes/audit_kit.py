# SPDX-License-Identifier: Apache-2.0
from pack import W,deterministic,digest
import zipfile,json,sys
scripts='blocks.py census.py ledger.py local_checks.py logic.py parent55.py physical.py replay66.py roundtrip.py runner.py six_check.py structural.py'.split()
data=json.loads((W/'RESULTS.json').read_text())
names=['s1_patch.diff','s1_generator.zip','RESULTS.json',*data['receipt_sha256'],*scripts]
if (W/'RESULTS.md').exists():names.append('RESULTS.md')
with zipfile.ZipFile(W/'s1_audit.zip','w') as z:
    for name in sorted(names):deterministic(z,name,(W/name).read_bytes())
    for name in ('LICENSE','NOTICE'):deterministic(z,name,(W/'generator'/name).read_bytes())
with zipfile.ZipFile(W/'s1_audit.zip') as z:
    assert z.testzip() is None
    if '--test' in sys.argv:
        assert not (W/'smoke').exists()
        z.extractall(W/'smoke')
print('kit',digest(W/'s1_audit.zip'))

