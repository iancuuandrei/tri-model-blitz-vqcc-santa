# SPDX-License-Identifier: Apache-2.0
"""Repeat the interrupted cache check with a fresh report directory."""
from pathlib import Path
import sys
here=Path.cwd()
assert here.name=='cmain'
assert not (here/'stack/local/cached.kmb').exists()
assert not (here/'receipts/cacheResume').exists()
sys.path.insert(0,str(here))
p=here/'cache11.py'
src=p.read_text()
needle="report=ROOT/'receipts'/'cache11'"
assert src.count(needle)==1
exec(compile(src.replace(needle,"report=ROOT/'receipts'/'cacheResume'"),str(p),'exec'),dict(__name__='__main__',__file__=str(p)))
assert (here/'receipts/cacheResume/certified.json').read_bytes()==(here/'receipts/cache11/certified.json').read_bytes()
print('VERIFIED identical cached operations')
