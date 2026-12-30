# SPDX-License-Identifier: Apache-2.0
from strike import *
from raw156 import raw_check
out=Path('extreme')
out.mkdir(exist_ok=True)
for name in NAMES:
    for m in (16,14,12):
        trial(name,'B14m'+str(m),False,True,folder='extreme')
        gc.collect()
raw_check.run(sorted(out.glob('*.npz')))
