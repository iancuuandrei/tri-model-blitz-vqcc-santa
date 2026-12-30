# SPDX-License-Identifier: Apache-2.0
from deep142 import *
def run_stage(p,one,prior):
    activate()
    repair142.prefix_relax=gradual
    # Guard the two distinct routes; working-set and accelerator controls stay in force.
    for track in (12,11):
        if done(2530):break
        start_from=best(track)
        l=prior(start_from)
        j=min(l)-2
        if j<2:continue
        tag=f'a{track}_b{j}'
        log('deep_start',src=start_from.stem,track=track,elapsed=clock()-start)
        src=rearranged(p,start_from,l,j,16,7811,tag+'_reorder')
        out=fit_wave(p,src,l,j,('trellis',16,15),tag+'_m16',seed=7101)
        if track==12 and not done(2480) and success(out):
            loop(p,track,prior,2480)
    if not done(2680):loop(p,12,prior,2680)

