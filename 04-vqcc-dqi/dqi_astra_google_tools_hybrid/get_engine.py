# SPDX-License-Identifier: Apache-2.0
"""Install the compiled simulator in the assigned directory only."""
from pathlib import Path
import hashlib, urllib.request, zipfile
root=Path(__file__).resolve().parent/'engine'
root.mkdir(exist_ok=True)
name='kickmix_engine-0.6.0-cp312-abi3-manylinux_2_28_x86_64.whl'
want='76f02ccec00ab9782d6aaca0b9d179d2174dfea80db1fa625aa8369e0e11d178'
base='https://github.com/manwithacat/kickmix-engine/releases/download/v0.6.0/'
for n in ('SHA256SUMS.txt',name):
    if not (root/n).is_file():
        with urllib.request.urlopen(base+n,timeout=60) as resp:
            data=resp.read()
        if n==name:assert hashlib.sha256(data).hexdigest()==want
        (root/n).write_bytes(data)
assert hashlib.sha256((root/name).read_bytes()).hexdigest()==want
assert want+'  '+name in (root/'SHA256SUMS.txt').read_text()
with zipfile.ZipFile(root/name) as z:
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
    z.extractall(root/'local')
print('Pinned Linux x86_64 wheel ready',want)
