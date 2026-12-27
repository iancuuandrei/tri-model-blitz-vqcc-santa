# SPDX-License-Identifier: Apache-2.0
from common import *
def verify(tag):
    root=BASE/tag
    folder=root/'output'
    f=folder/'invsqrt.kmb'
    for l in (root/'expected.sha256').read_text().splitlines():
        h,s=l.split('  ');assert sha(root/s)==h
    result=native(f.read_bytes())
    ledger=json.loads((folder/'stages.json').read_text())
    assert result['sha256']==sha(f)==ledger['kmb_sha256'] and result['status']=='PASS'
    build=json.loads((folder/'build.json').read_text())
    assert result['rotations']==33 and result['direct_T']==1
    print(tag,result,flush=True)
    write('base_'+tag,dict(native=result,ledger=ledger,rows=build['rows']))
if __name__=='__main__':
    for t in sys.argv[1:]:verify(t)
