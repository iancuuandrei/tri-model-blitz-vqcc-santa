# SPDX-License-Identifier: Apache-2.0
import guard140
from pathlib import Path
import sys
files=[p for p in sorted(Path('exports').glob('*.npz')) if not Path('receipts',p.stem+'.raw.json').exists()]
if len(sys.argv)>1:files=[Path('exports',s+'.npz') for s in sys.argv[1:]]
print('replaying',len(files),flush=True)
if files:
 sys.argv=['raw142.py',*map(str,files)]
 import raw142
