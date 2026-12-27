# SPDX-License-Identifier: Apache-2.0
"""Bounded local readiness wait for two independent source variants."""
from validate import ROOT,main
from types import SimpleNamespace
import time,sys,traceback
import kickmix, kickmix_engine.dqi, dqi_fast_rank
from dqi import verify_submission_dqi
print('engine and official sampler loaded', flush=True)
pending=sys.argv[1:] or ['early','hybrid']
deadline=time.monotonic()+2400
while pending and time.monotonic()<deadline:
    for name in pending.copy():
        folder=ROOT/name
        ready=folder/'post_0_8.done'
        if ready.is_file():
            path=ROOT/ready.read_text().strip()
            dst=ROOT/'receipts'/name
            try:
                if not (dst/'smoke.json').is_file():
                    main(SimpleNamespace(circuit=path,dest=dst,threads=1,action='smoke'))
            except Exception:
                traceback.print_exc()
            pending.remove(name)
        elif 'Traceback (most recent call last)' in (folder/'build.log').read_text():
            print('compiler stopped',name,flush=True)
            pending.remove(name)
    if pending:time.sleep(8)
if pending:raise SystemExit('Not finalized: '+str(pending))
