# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for the reusable, fail-closed compiler API."""
from matrix120 import *
from tag120 import mark

def run():
    os.environ['COUNT_LIVE']='0'
    A=1501
    core,X,Y,_=core_fixture(A,64,16)
    p,q=[alpha(A,3,'affine',s) for s in (120,603)]
    kmb=kc.encode_kmb(core)
    try:checked_loader(kmb,X,Y,p,q,3)
    except ValueError as err:
        assert 'reverse replay fails' in str(err)
        print(err)
    else:raise AssertionError('unsafe inverse accepted')
    for args,dst in [
        (dict(method='conjugate',X=X,Y=Y,a_prev=p,a_next=p),'matrix/A1501_K64_r16/affine_b3.kmb'),
        (dict(method='conjugate',X=X*0,Y=X^Y,a_prev=p*0,a_next=p,first=True),'shared64/angle_k_0.kmb'),
        (dict(method='strict',X=X,Y=Y,a_prev=p,a_next=q),'strict/A1501_affine_b3.kmb')]:
        raw,receipt=checked_loader(kmb,b=3,**args)
        assert raw==Path(dst).read_bytes()
        print(dst,receipt['ccx'],receipt['Q'],peak())
    ops,delta=mark(core,X^Y)
    X[:,0]&=126
    for m in ('affine','perbank'):
        p,q=[alpha(A,3,m,s) for s in (120,603)]
        raw,receipt=checked_loader(kc.encode_kmb(ops),X,X^delta,p,q,3,method='tagged_'+m)
        dst=f'variable/A1501_{m}_b3.kmb'
        assert raw==Path(dst).read_bytes()
        print(dst,receipt['ccx'],receipt['Q'],peak())
    print('PASS',peak(),peak_commit())
if __name__=='__main__':run()
