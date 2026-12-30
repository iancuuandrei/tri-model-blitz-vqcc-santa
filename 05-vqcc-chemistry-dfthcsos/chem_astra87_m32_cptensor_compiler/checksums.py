# SPDX-License-Identifier: Apache-2.0
"""Hash the delivery tree in stable relative-path order."""
import os,sys,hashlib
from pathlib import Path
os.chdir(Path(__file__).parent)
def sha(f):
    with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
dest=Path('SHA256SUMS.txt')
skip={dest,Path('tei.npy'),Path('ref_packed.npy'),Path('ref_meta.npz'),Path('h0.npy')}
paths=sorted([f for f in Path('.').rglob('*') if f.is_file() and f not in skip and '__pycache__' not in f.parts],key=lambda p:p.as_posix())
assert not any(f.suffix.lower()=='.kmb' for f in paths)
lines=''.join(sha(f)+'  '+f.as_posix()+'\n' for f in paths)
if sys.argv[1]=='write':dest.write_bytes(lines.encode('utf8'))
elif sys.argv[1]=='check':assert lines==dest.read_bytes().decode('utf8')
else:raise ValueError('write or check')
print(len(paths),sha(dest))
