# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from provision import sha
root=Path(__file__).resolve().parent
items=(root/'SOURCES.sha256').read_text(encoding='utf-8').splitlines()
for line in items:
    key,name=line.split('  ',1)
    p=(root/name).resolve()
    assert p.is_relative_to(root) and p.is_file() and sha(p)==key,name
print(len(items),'source members verified')
