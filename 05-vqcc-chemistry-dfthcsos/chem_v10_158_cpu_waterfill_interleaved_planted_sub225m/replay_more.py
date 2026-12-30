# SPDX-License-Identifier: Apache-2.0
from raw156 import *
from schedule import NAMES
import time
g.assert_cap()
assert all(Path('chem/base_'+name+'.raw.json').exists() for name in NAMES)
def pending():
    start=time.monotonic()
    while True:
        candidates=sorted(p for p in Path('chem').glob('*.npz') if p.name.startswith(('11_','12_')) and p.with_suffix('.json').exists())
        todo=[p for p in candidates if not p.with_suffix('.raw.json').exists() and
              ('_P' in p.name or p.name.endswith(('_forced.npz','_inter.npz')) or time.monotonic()-start>120)]
        if len(candidates)==99 and not todo and all(p.with_suffix('.raw.json').exists() for p in candidates):return
        if not todo:
            assert time.monotonic()-start<1200
            time.sleep(3)
            continue
        yield from todo
raw_check.run(pending())
print('REPLAYED',g.peak_rss_bytes())

