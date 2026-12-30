# SPDX-License-Identifier: Apache-2.0
"""Load CPU modules before waiting. CUDA initialization occurs only on idle hardware."""
import sys,datetime
from train import main,guard,t,Path,clock
import time
assert not t.cuda.is_initialized()
prior=0
while not guard.stopping():
    used=int(guard.smi())
    foreign=guard.smi('compute-apps','pid')
    if clock()>prior or not used:
        with open('logs/availability.log','a') as f:print(datetime.datetime.now().astimezone().isoformat(),used,foreign.replace('\n',','),file=f)
        prior=clock()+10
    if not used and not foreign and not Path('hold.cpu').exists():
        assert not t.cuda.is_initialized()
        main()
        break
    time.sleep(2)
