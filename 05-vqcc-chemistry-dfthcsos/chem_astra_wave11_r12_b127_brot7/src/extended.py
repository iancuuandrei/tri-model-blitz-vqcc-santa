# SPDX-License-Identifier: Apache-2.0
"""Continue from this extraction's deterministic localized seed."""
from rebuild import run,digest,src,work,stage
import sys,json
def extension(op):
    if op=='accuracy':
        run('integrated','tail2:i1:hub:87:201:8:2.5e-7','i1')
        run('finalists','i1 fin 9','fin')
        run('unpriced','fin48 clean 160','clean')
        run('frontier','fin48 clean160','bestjoint')
        run('measure','i1 fin48 fin47 fin46 fin45','finjoint')
    elif op=='alternate':
        run('unpriced','pick48 free 150','free')
        run('frontier','pick48 free20 free150','pareto')
    elif op=='live':
        run('live','tail2:v1:hub:95:193:9:4e-7','v1')
    elif op=='tests':run('checks')
    else:stage(op)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run with assertions enabled')
    for op in sys.argv[1:]:extension(op)
