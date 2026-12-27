# SPDX-License-Identifier: Apache-2.0
from common import *
def verify(name):
    folder=BASE/'work'/name/'output'
    f=folder/'invsqrt.kmb'
    result=native(f.read_bytes())
    ledger=json.loads((folder/'stages.json').read_text())
    assert result['sha256']==sha(f)==ledger['kmb_sha256']
    build=json.loads((folder/'build.json').read_text())
    print(name,result,flush=True)
    write('native_'+name,dict(native=result,ledger=ledger,rows=build['rows']))
    assert result['status']=='PASS'
if __name__=='__main__':
    verify(sys.argv[1])
