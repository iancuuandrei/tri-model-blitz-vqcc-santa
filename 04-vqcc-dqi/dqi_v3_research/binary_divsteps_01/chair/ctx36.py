# SPDX-License-Identifier: Apache-2.0
from archive36 import *
def context():
    rows=ledger()
    cnt=Counter()
    for stage,t,path,attr in rows:
        for i,k in enumerate(path):
            label=k.split('/')[-1]
            if label=='narrow19':
                where=stage+' | '+' > '.join(path[max(0,i-6):i])
                cnt[where]+=t;break
    for where,t in cnt.items():print(t/19,where,flush=True)
    with zipfile.ZipFile(OLD/'evidence.zip') as z:
        print([i.filename for i in z.infolist() if i.file_size<500000 and ('inverse' in i.filename or 'call' in i.filename or 'count' in i.filename)])
        print([i.filename.split('/')[-1] for i in z.infolist() if i.filename.startswith('isolated/stack/') and i.file_size<1000000][:80])
if __name__=='__main__':context()
