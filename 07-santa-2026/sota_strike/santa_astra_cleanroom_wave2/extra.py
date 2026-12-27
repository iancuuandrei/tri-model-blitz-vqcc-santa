"""Use two free CPU slots while the last primary polish queue occupies one.
Read one immutable verified checkpoint. Only the admission process publishes.
"""
from batch import *
def main():
    j=json.loads(Path('head.json').read_text())
    path=Path('checkpoints')/j['checkpoint']/'best.csv'
    assert sha(path)==j['sha256']
    pr=programs(path)
    # After the first campaign, the <=230 rows most often converted changes to
    # runnable programs. Give them one additional smaller-temperature pass.
    ids=[i for i in top if len(pr[i])<=231 and len(pr[i])-target[i]>=7]
    ids.sort(key=lambda i:-(len(pr[i])-target[i])*(1.3 if len(pr[i])<210 else 1))
    ids=ids[:102]
    active=[]
    for k in range(2):
        part=ids[k::2]
        name='extra'+str(k)
        spec=make_wave(name,part,pr,6.1,1648529+k*84613,.48 if k else .60,'anneal' if k else 'reheat',.14,exe='repair_wave')
        active.append((spawn(spec),spec))
    rcs=[p.wait() for p,j in active]
    for rc,(p,j) in zip(rcs,active):
        if rc:raise RuntimeError((j['name'],rc))
        check(j)
    print('completed',len(ids))
if __name__=='__main__':main()
