# SPDX-License-Identifier: Apache-2.0
"""Reopen all physical endpoints and audit the complete nested spaces.
Emit one representative witness for every width on every new SHL chain."""
from compile94 import *
from locks94 import Lock,rref
def audit(folder):
    folder=Path(folder).resolve()
    info=json.loads((folder/'report.json').read_text())
    lock=Lock(info['widths'],info['plant'],info['seed'])
    assert lock.checks==[tuple(x) for x in info['checks']]
    rounds=[]
    for stem in ('initial','table'):
        path=folder/(stem+'.npz');rec=json.loads(path.with_suffix('.cpu.json').read_text())
        assert sha(path)==rec['sha256']
        q=np.load(path)['angle_words'];lock.check(q)
        checks=[]
        for k,r in enumerate(info['widths']):
            if not r:continue
            x,y=col.ends(q,k)
            c=ctrl(x,y,rref(lock.checks[:r]),info['plant'])
            m=len(f.coeffs(x,y)[1])
            assert m==30-r
            c.update(m=m,k=k)
            checks.append(c)
        rounds.append(dict(name=stem,archive=rec['sha256'],controls=checks))
    reps=[]
    for r in sorted(set(info['widths'])-{0}):
        k=max(i for i,v in enumerate(info['widths']) if v==r)
        x,y=col.ends(q,k)
        z=compile_case(x,y,30-r,info['plant'],rref(lock.checks[:r]),'555' if r==10 else '87',k,folder/f'representative{k}.json.gz')
        reps.append(z)
    dump(folder/'controls.json',dict(rounds=rounds,representatives=reps,peak_host_bytes=peak_rss()))
    print(folder.name,len(checks),[(z['k'],z['m'],z['ccx']) for z in reps],flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:audit(D/'runs'/name)

