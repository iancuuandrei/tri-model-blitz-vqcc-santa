# SPDX-License-Identifier: Apache-2.0
from guard140 import WORK_DIR as root,sha256_file as sha
from pathlib import Path
assert root==Path.cwd()
dest=root/'SHA256SUMS.txt'
files=[p for p in root.rglob('*') if p.is_file() and p!=dest and '_tmp' not in p.parts and '__pycache__' not in p.parts]
assert not any(f.suffix=='.tmp' for f in files)
rel=lambda p:p.relative_to(root).as_posix()
dest.write_text(''.join(f'{sha(p)}  {rel(p)}\n' for p in sorted(files,key=rel)),encoding='utf-8',newline='\n')
seen=set()
for line in dest.read_text().splitlines():
    digest,name=line.split('  ',1)
    p=root/name
    assert name not in seen and p.is_relative_to(root) and digest==sha(p)
    seen.add(name)
assert seen==set(map(rel,files))
print(len(files),'hashes rechecked',sha(dest))

