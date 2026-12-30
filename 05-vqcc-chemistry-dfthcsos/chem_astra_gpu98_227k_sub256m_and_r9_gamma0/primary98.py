# SPDX-License-Identifier: Apache-2.0
"""Astra 98 primary queue. Launch in H1 through H5 order, with independent CPU receipts."""
from queue96 import *
from hybrids98 import designs
from concurrent.futures import ThreadPoolExecutor
primary=[
 'H1/H1/6/1/35/std',
 'H1mix/H1mix/6/1/36/std',
 'H2B3/H2B3/5/1/27/std',
 'H2/H2/6/1/28/std',
 'H1ordered/H1mix/6/1/36/imp8,quad7',
 'H1right/H1right/6/1/37/std',
 'H2lite/H2lite/7/1/34/imp7,quad7',
 'H2six/H2six/6/1/29/std',
 'H3/H3/5/1/26/std',
 'H3safe/H3safe/6/2/30/imp10,quad6',
 'H4/H4/6/1/28/imp8,quad6',
 'H4safe/H4safe/5/1/25/std',
 'H5/H5/6/1/25/std',
 'H5pair/H5pair/5/1/24/imp8',
]
def build(s):
    a,d,r,t,k,mods=s.split('/')
    return ('arm_'+a,['trial98.py','endgame',a,d,r,t,k,mods])
def main():
    n=int(sys.argv[1])
    assert 1<=n<=6
    items=[build(s) for s in primary]
    assert (D/'runs/endgame/warm_start.json').exists()
    with (D/'primary.plan.json').open('x') as f:json.dump(dict(workers=n,jobs=items),f,indent=2)
    queue(items,n)
if __name__=='__main__':main()

