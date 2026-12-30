# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss
limit_rss(1038)
import hashlib,sys
from pathlib import Path
D=Path(__file__).parent.resolve()
manifest=D/'SHA256SUMS.txt'
def lines():
    for p in sorted(D.rglob('*')):
        if p==manifest or not p.is_file():continue
        assert p.resolve().is_relative_to(D)
        with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
        yield h+'  '+p.relative_to(D).as_posix()
content=list(lines())
if '--verify' in sys.argv:
    expected=manifest.read_text().splitlines()
    assert expected==content,sorted(set(expected)^set(content))[:10]
    print('Manifest verified',len(content),'files')
else:
    manifest.write_text('\n'.join(content)+'\n',encoding='utf-8')
    print('Manifest created',len(content),'files')

