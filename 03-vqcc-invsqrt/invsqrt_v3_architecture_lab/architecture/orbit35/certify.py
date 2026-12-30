# SPDX-License-Identifier: Apache-2.0
"""Check all branch-dependent signs, all legal inputs, and exact net angle."""
from env35 import *
from branches import proof_batch,B
from short_parity import cache
from time import monotonic
def prove(name):
    folder=ROOT/name;path=folder/'invsqrt.kmx'
    assert sha(path)==read(folder/'ledger.json')['kmx']
    assert sha(folder/'invsqrt.kmb')==read(folder/'ledger.json')['sha256']
    then=monotonic()
    report={}
    for i in range(1,N+1,262144):
        x=np.arange(i,min(i+262144,N+1),dtype=np.int64)
        res=proof_batch(path,x,{})
        elapsed=res.pop('seconds')
        count=res.pop('domain')
        if not report:report={'summary':res,'domain':0}
        assert report['summary']==res and count==len(x)
        report['domain']+=count
    assert report['domain']==N
    report['elapsed']=monotonic()-then
    save(folder/'proof.json',report)
    print(name,report,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:prove(name)
