# SPDX-License-Identifier: Apache-2.0
from series142 import *
def run_stage(p,one,prior):
    activate()
    fast142.test=fit_wave
    paths={}
    for track in (11,12):
        src=begin(p,one,prior,track)
        log('start_chain',track=track,src=src.stem,elapsed=clock()-start)
        suffix=chain(p,src,prior,f'r{track}',13,2250)
        pairs=even(p,src,prior,f'e{track}',12,2420)
        paths[track]={'suffix':suffix,'pairs':pairs}
    for track in (11,12):
        s=paths[track]['suffix']
        while s is not None and not done(2410):
            j=min(prior(s))-1
            if j<1:break
            inc=(even if j in (12,10) else chain)(p,s,prior,f'r{track}',j,2410)
            if inc is None:break
            s=inc
        s=paths[track]['pairs']
        while s is not None and not done(2470):
            j=min(prior(s))-2
            if j<2:break
            inc=even(p,s,prior,f'e{track}',j,2470)
            if inc is None:break
            s=inc


