# SPDX-License-Identifier: Apache-2.0
"""Reproduce the Santa audit in a new local directory without altering any primary source."""
from pathlib import Path
import subprocess,sys,os
from budget import check_rss
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    if (ROOT/'replay').exists():raise SystemExit('Use a clean extraction of the source archive')
    for s in ('exact_toy','reproduce_lab','independent','extras','retrospective','negative_controls'):
        print('Running',s,flush=True)
        subprocess.run([sys.executable,'-B',str(ROOT/(s+'.py'))],cwd=ROOT,check=True)
    print('Audit complete',check_rss())
