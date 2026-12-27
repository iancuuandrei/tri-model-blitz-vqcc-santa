# SPDX-License-Identifier: Apache-2.0
"""The two Gray flags in Neon's high-scale domain use folded low bits."""
from rare import synth, cols, cheby
from model import front, main, fold
from scale import and3,unand3,project,drop
import numpy as np

def prepare(c,config):
    from affine import from_config
    k,q,d,p=front(np.arange(1,256),config['rule'],config['mid'])
    p=fold(p,q,k)
    u=2*p+from_config(config['config'])[1][(p>>7)+2048]
    y,r=main(q,u)
    v=cols(q,7)
    a=((k==8)|(k==9)).astype(int)
    b=(k>=9).astype(int)
    ypost=cols(y,25)+v[:3]+cols(r,2)
    c.rec8=synth(cols(d,19)+v,a)
    c.rec9=synth(cols(p,19)+v,b)
    c.posts=synth(ypost,(k>=8).astype(int)),[synth([w[:63] for w in ypost],v[:63].astype(int)) for v in (k!=9,k!=10)]
    c.scale_debt=c.bit()
    def repay():
        # [k>=8] = f8 OR f9 on all eleven classes.
        c.z(31,c.scale_debt)
        c.z(32,c.scale_debt)
        c.cz(31,32,c.scale_debt)
    c.install(len(c.ops),repay)

def park(c,w,signals,net):
    start=len(c.ops)
    b=c.hmr(w)
    def rebuild():
        e=and3(c,[33,34,35])
        t=project(c,signals,net)
        c.ccx(e,t,w)
        c.z(w,b)
        drop(c,signals,net,t)
        unand3(c,[33,34,35],e)
    c.install(start,rebuild)
    c.free_([w])

def park9(c,p,v):
    # A controlled affine permutation of the four low positions. The
    # q, P controls here are independent of their respective targets.
    w=p[1]
    ctl=[v[1],v[2],v[6],p[6],p[8], '1']
    c.xor(w,*ctl)
    c.cx(p[2],p[3])
    c.ccx(32,w,p[2])
    c.cx(p[2],p[3])
    c.xor(w,*ctl)
    c.xor(p[0],32);c.xor(p[1],32)
    c.ccx(32,v[1],p[0])
    park(c,32,p+v,c.rec9)
