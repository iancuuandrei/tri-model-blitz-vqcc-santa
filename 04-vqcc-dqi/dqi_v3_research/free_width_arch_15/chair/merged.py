# SPDX-License-Identifier: Apache-2.0
"""Merge the two swaps across a clock boundary. The outer clock has a
two-word detector in between. The inner fold has no detector at the cut.
"""
from compact import *
from functools import partial
def merged(s,w,reverse):
    return compact(s,w,reverse,fold=partial(middle,fuse=True),fuse=True)

def main():
    check7()
    q='--fast' in sys.argv
    res=study(merged,q,65)
    a=res['reference_gates']
    if q:return
    b=read(ROOT15/'receipts'/'compact.json')['VERIFIED']['reference_gates']
    for k in ('input_sha','output_sha','peak_Q','rows','sign_lane_pairs'):
        assert a[k]==b[k],k
    outer=4*12*sum(m-2 for m in range(3,16))
    inner=4*12*(sum(m-1 for m in range(3,10))+sum(17-m for m in range(10,16)))
    for k in ('forward','return'):
        p=b[k+'_ledger'];t=a[k+'_ledger']
        assert p['routing']-t['routing']==outer//2
        assert p['fold']-t['fold']==inner//2
        assert b[k+'_T']-a[k+'_T']==(inner+outer)//2
    res['removed_T']=dict(outer=outer,fold=inner,total=outer+inner)
    finish15('merged',res)
if __name__=='__main__':main()
