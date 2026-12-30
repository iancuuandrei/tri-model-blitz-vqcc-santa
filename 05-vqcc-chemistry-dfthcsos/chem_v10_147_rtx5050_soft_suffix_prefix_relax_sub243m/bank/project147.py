# SPDX-License-Identifier: Apache-2.0
"""Extend #98 disjoint assignment to wide chains, common free row syndrome."""
import sys,os
from pathlib import Path
os.environ['SHAPE144']='11_127_'+sys.argv[1]
import project96 as p,soft144
from working_set import limit_rss,peak_rss
limit_rss(200)
import numpy as np
soft144.install()
p.arrangement=lambda q,w,e,h,cfg:np.arange(75)
def chains(name):
    if name=='B14':return [(13,15,'omega')]
    if name=='S9':return [(3,7,20),(7,11,20),(11,15,20)]
    if name=='S9mix':return [(3,11,20),(11,13,'omega'),(13,15,'omega')]
    if name=='S10':return [(3,13,20),(13,15,'omega')]
    if name=='S11':return [(3,15,20)]
    if name=='S11m18':return [(3,15,18)]
    if name=='S11m22':return [(3,15,22)]
    raise KeyError(name)
def main(v,tasks):
    src=p.HERE.parent/'exports'/('order'+v+'.npz')
    raw=p.Raw()
    with np.load(p.HERE.parent/'context.npz') as z:
        raw.d=z['d'];raw.gap=float(z['gap'])
        raw.target=raw.M+np.outer(raw.d,raw.d)*(2*max(raw.gap-3.914912,0)/(raw.d@raw.d)**2)
    for task in tasks:
        folder=p.HERE/'layout'/(task+'_'+v)
        folder.mkdir(exist_ok=True,parents=True)
        if (folder/'config.json').exists():continue
        spec=[dict(start=a,stop=b,mode=m) for a,b,m in chains(task)]
        cfg=dict(seed=966,quad=7,chains=spec,design=task)
        print('BEGIN',task,flush=True)
        q,w,o=p.project(raw,folder,src,cfg,4 if task!='S11m18' else 2,1)
        p.verify_partition(q,spec)
        assert peak_rss()<240000000
        print('PROJECTED',task,peak_rss(),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
