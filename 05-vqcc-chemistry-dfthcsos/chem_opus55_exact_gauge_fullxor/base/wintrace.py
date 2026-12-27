# SPDX-License-Identifier: Apache-2.0
"""Trace the 3|8 window: creations, releases, live size, and re-requests."""
from window import *
import window as W
def trace(k,protect=5,seed=None):
    path=Path(f'initial38_27/angle_k_{k}.plan')
    outs,_,_=extract(path)
    q,events=read_prefix(path)
    pre=sum(1 for e in events if e[1] is not None)
    created=[];released=[]
    orig_create=None
    # replay build() but count; reuse the module functions by monkeypatching new_and/measure
    cnt={'create':0,'release':0}
    o_new_and=W.new_and; o_measure=W.measure
    hist=[]
    def new_and(qq,target,rng):
        cnt['create']+=1; hist.append(('c',len(qq)-9))
        return o_new_and(qq,target,rng)
    def measure(qq,t):
        cnt['release']+=1; hist.append(('r',len(qq)-9))
        return o_measure(qq,t)
    W.new_and=new_and; W.measure=measure
    cost,det=W.build(k,path,None,Random(235+k if seed is None else seed),protect=protect)
    W.new_and=o_new_and; W.measure=o_measure
    print(k,'cost',cost,det,'prefix creations',pre,'window creations',cnt['create'],'releases',cnt['release'])
    # releases that happen while live < limit (forced by nothing)
    print(' live sizes at releases (first 40):',[h[1] for h in hist if h[0]=='r'][:40])
    print(' live sizes at creations (first 40):',[h[1] for h in hist if h[0]=='c'][:40])
for k in [0]:
    trace(k)
