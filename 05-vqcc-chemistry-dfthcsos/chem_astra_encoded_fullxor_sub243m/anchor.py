# SPDX-License-Identifier: Apache-2.0
from retime import *
if __name__=='__main__':
    dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True)
    for it in range(int(sys.argv[2])):
        for k in [0,11,1,5,7]:
            origin='seed/initial38_27' if k==1 and it%2==0 else 'run27'
            rep=trial(k,origin,dest,15+it,50000,4,32+it%2,20000)
            with (dest/f'search{k}.jsonl').open('a') as f:print(json.dumps(rep),file=f)
