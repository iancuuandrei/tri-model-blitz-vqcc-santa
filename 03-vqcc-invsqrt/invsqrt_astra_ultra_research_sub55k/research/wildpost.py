# SPDX-License-Identifier: Apache-2.0
"""Retarget the endpoint from the actual post-feedback table."""
from wildpivot import *
import postmux
def go(src='wvp1_winner',dest='wvs1',code=1):
    f=BASE/f'receipts/{src}.json'
    frozen=BASE/f'receipts/{dest}.json'
    if not frozen.exists():write(dest,dict(winner=read(src)['winner'],snapshot_of=src,source_digest=sha(f)))
    postmux.table=lambda:alltable(int(code))
    postmux.go(dest,14,30)
if __name__=='__main__':go(*sys.argv[1:])
