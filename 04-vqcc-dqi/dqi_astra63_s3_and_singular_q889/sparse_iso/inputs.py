# SPDX-License-Identifier: Apache-2.0
"""Check all archived source digests and refuse existing circuit inputs, including nested archives."""
from pathlib import Path,PurePosixPath
import hashlib,zipfile,io,json
from provision import sha
root=Path(__file__).resolve().parent
def check(name,data):
    name=PurePosixPath(name.replace(chr(92),'/'))
    assert not name.is_absolute() and '..' not in name.parts and ':' not in str(name),name
    assert name.suffix.lower() not in {'.kmb','.kmx','.dll','.pyd','.exe','.pyc','.so','.obj','.a','.lib','.npz','.qed'},name
    assert not data.startswith(bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf')),name
    if data.startswith(b'PK\x03\x04'):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in z.namelist():check(n,z.read(n))
if __name__=='__main__':
    count=0
    for ln in (root/'SOURCES.sha256').read_text().splitlines():
        digest,n=ln.split('  ',1)
        p=root/n
        assert p.resolve().is_relative_to(root) and sha(p)==digest,n
        check(n,p.read_bytes())
        count+=1
    assert not any(p.suffix.lower() in {'.kmb','.kmx','.qed'} for p in root.rglob('*'))
    print('Checked source hashes',count,'input circuits',0)
