# SPDX-License-Identifier: Apache-2.0
from relation import *
from collections import defaultdict
def measure():
    words=np.load('inherited/guarded.npz')['angle_words']
    rows,raw=data(0,words)
    output=subprocess.check_output([str(Path('k0_probe.exe').resolve()),'16'],input=raw)
    stats=defaultdict(list)
    for line in output.splitlines():
        trial,checks,planes,*q=map(int,line.split())
        S=span([v*sum(1<<(7*j)for j in bits(c)) for a,b,c in zip(q[::3],q[1::3],q[2::3]) for v in (a,b)])
        stats[checks].append(dict(trial=trial,planes=planes,rank=len(S),contains=all(solve(S,x)!=None for x in rows[:-1])))
    for d,run in stats.items():
        print('checks',d,'required rank for this construction',210-d,'best rank',max(x['rank'] for x in run),
              'max planes',max(x['planes'] for x in run),'containing spans',sum(x['contains'] for x in run))
    Path('k0_probes.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':measure()
