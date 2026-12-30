# SPDX-License-Identifier: Apache-2.0
from common import *
import re
sys.path.insert(0,str(BASE/'work/key7'))
from core import norm_root
def prepare():
    data=[]
    for n,r in [(10,norm_root.NET10),(11,norm_root.NET11)]:
        gates=['%x'%(a*16+b) for t,a,b,p in r];m=[]
        for k in range(1,10):
            m.append('%x'%sum((sum(j<=k for j in p)%2)<<i for i,(t,a,b,p)in enumerate(r)))
        data.append(' '.join([str(n),'9',str(len(gates)),*gates,*m]))
    for pat,n in [('shift_10_14*.log',10),('shift_11_16*.log',11),('median11_16a.log',11)]:
        for f in (BASE/'receipts').glob(pat):
            for line in f.read_text().splitlines():
                if ' steps ' not in line or ' faults ' not in line:continue
                header,q=line.split(' steps ',1);g,b=q.split(' masks ');M=e=b.split(' faults ')[0]
                errors=int(header.split('errors ')[-1].split()[0])
                if errors>4:continue
                label=' '.join([str(n),'9',str(len(g.split())),g,M])
                if label not in data:data.append(label)
    print(len(data),data[:2])
    (BASE/'scratch/trans65.txt').write_text('\n'.join(data)+'\n')
if __name__=='__main__':prepare()
