# SPDX-License-Identifier: Apache-2.0
"""Verify the immutable source tree and both deterministic outputs."""
from pathlib import Path
import hashlib,sys
ROOT=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(name):
    for line in (ROOT/name).read_text().splitlines():
        digest,relative=line.split('  ',1)
        p=(ROOT/relative).resolve()
        assert p.is_relative_to(ROOT) and sha(p)==digest,relative
    print(name,'OK')
if __name__=='__main__':
    check('MANIFEST.sha256')
    if 'manifest' not in sys.argv:check('expected.sha256')
