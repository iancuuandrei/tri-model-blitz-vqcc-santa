# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
for item,expected in json.loads((root/'expected.json').read_text()).items():
    assert hashlib.sha256((root/item).read_bytes()).hexdigest()==expected,item
    print('OK',item,expected)
