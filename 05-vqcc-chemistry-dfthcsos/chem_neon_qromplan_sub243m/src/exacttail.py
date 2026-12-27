# SPDX-License-Identifier: Apache-2.0
from retime import *
if __name__=='__main__':
    dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True)
    for k in map(int,sys.argv[2:]):
        origin='seed/initial38_27' if k==1 else 'run27'
        rep=trial(k,origin,dest,31,50000,4,32,-2400)
        (dest/f'report{k}.json').write_text(json.dumps(rep,indent=2)+'\n')
