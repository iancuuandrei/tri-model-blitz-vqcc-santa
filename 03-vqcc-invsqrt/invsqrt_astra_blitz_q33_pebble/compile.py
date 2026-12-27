# SPDX-License-Identifier: Apache-2.0
"""Build a closed circuit from the arithmetic and a selected pebble plan."""
import json, traceback, argparse,sys
import carry,lower,router,scale,front,build,mainstage
from core import *
carry.activate()

def make(coeff,q,seq,stream=None):
    c=Tape(q)
    F,d,v=lower.start(c)
    D=front.div1(c,d,v)
    P=front.div2(c,D,v)
    F=scale.saturate(c,F,P,v)
    U=lower.correction(c,P,v)
    if stream is not None:stream.F=F
    reg,finish=mainstage.divide(c,U,v,*seq['bm'],stream=stream)
    undo=c.rev(c.ops)
    c.tag('END')
    ledger=stream.low(c,reg,v) if stream else router.render(c,F,reg,v,coeff,seq.get('ops'),(),seq.get('method','short'))
    finish()
    stages=c.summary()
    if 'estimated_backend' in seq and stream is None:
        true=sum(a+b for nm,_,_,a,b in stages if nm.startswith('BM') or nm=='END')
        assert true==seq['estimated_backend'],(true,seq,stages,ledger)
    c.ops.extend(undo)
    return c,dict(schedule=seq,stages=stages,endpoint=ledger,estimate=c.toffolis_exp(),rows=c.rows)

def compile_one(q,folder=None,schedule=None,stream=None):
    if schedule is None:schedule={'bm':[q-11,q-12,q-12]}
    build.make=lambda coef: make(coef,q,schedule,stream)
    build.build(folder or f'q{q}')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('widths',nargs='*',type=int,default=[35,34,33,32])
    a.add_argument('--prefix',default='q')
    a.add_argument('--plan',action='store_true')
    ns=a.parse_args()
    for q in ns.widths:
        if ns.plan:
            from optimizer import plan
            seq=plan(q)
        else:seq=None
        compile_one(q,ns.prefix+str(q),seq)

