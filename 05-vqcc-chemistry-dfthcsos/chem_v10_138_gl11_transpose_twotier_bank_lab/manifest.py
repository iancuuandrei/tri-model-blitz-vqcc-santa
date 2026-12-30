# SPDX-License-Identifier: Apache-2.0
from lab138 import *
paths=sorted(p for p in W.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt')
manifest=Path('SHA256SUMS.txt')
manifest.write_text(''.join(f'{sha(p)}  {p.relative_to(W).as_posix()}\n' for p in paths),encoding='utf8')
for line in manifest.read_text(encoding='utf8').splitlines():
    digest,rel=line.split('  ',1)
    assert sha(W/rel)==digest
print('SHA256 checked',len(paths),peak())
