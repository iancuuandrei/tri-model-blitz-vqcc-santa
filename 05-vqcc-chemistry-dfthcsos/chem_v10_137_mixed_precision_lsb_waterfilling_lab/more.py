# SPDX-License-Identifier: Apache-2.0
from mixed import *
from spectrum import T,solve
prefix=json.loads((T/'prefix.json').read_text())
for k in ('24','22','11','15'):
    kind='hybrid'
    r=prefix[k][kind]
    e=validate(np.array(r['edges']))
    np.save(T/f'{k}_certified.npy',e)
    energy=np.array(json.loads((T/f'{k}.json').read_text())[kind]['joint']['E'])[r['order']]
    for name in ('uniform','cons','aggr'):
        fit(k,kind,name,np.repeat(list(map(int,sched[name])),5),e)
    for m in ['335','200','385']:
        b=np.repeat(list(map(int,r['optimal'][m]['widths'])),5)
        fit(k,kind,'batch'+m,b,e)
    fit(k,kind,'lane335',solve(energy,'lane')['335']['b'],e)
save('more_peak.json',dict(peak_bytes=peak()))

