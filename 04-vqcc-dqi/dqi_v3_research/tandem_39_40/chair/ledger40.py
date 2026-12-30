# SPDX-License-Identifier: Apache-2.0
from r39base import *
import archive36 as b
from zipfile import ZipFile
def main():
    m,d,c,j,g,p,s=b.raw()
    print('stages',s[:1])
    print(*list(sorted(m.items(),key=lambda z:-z[1]))[:40],sep='\n')
    print('census',b.count()[0])
    rows=b.ledger()
    for stage in dict.fromkeys(r[0]for r in rows):
        cnt=Counter()
        for st,t,path,attr in rows:
            if st==stage:cnt['>'.join(path[-3:])]+=t
        print(stage,len(cnt),cnt.most_common(5))
    with ZipFile(b.OLD/'evidence.zip')as f:
        print([(i.filename,i.file_size)for i in f.infolist() if i.file_size>200000 or 'cost' in i.filename][:22])
    save(res/'active12.json',dict(records=m,fusion=c,jet=j,stages=s,source=sha(b.OLD/'evidence.zip')))
if __name__=='__main__':main()
