# SPDX-License-Identifier: Apache-2.0
"""Select only complete passing tables. The official raw replay runs separately."""
from audit111 import *
import shutil
def main():
    rows={}
    for line in Path('events.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['kind']=='fit111':rows[r['name']]=r
    files={}
    for name,r in rows.items():
        if not r['ok']:continue
        assert max(r['e1_mHa'],r['e2_mHa'])<=19.96 and r['lambda_eff']<=46.94
        origin=ROOT/'checks'/(name+'.npz')
        with np.load(origin,allow_pickle=False) as z:
            q=z['angle_words']
            assert q.shape==(1501,75) and z['W'].shape==(15,95,29)
            ranks=audit(q)
            keys=proof(q)
        rank=ranks['M16']
        reduced={j:x for j,x in enumerate(rank) if j>0 and x<30}
        deep={j:x for j,x in reduced.items() if x<=20 and (x!=16 or keys[j]['all_raw_zero'])}
        term=[j for j,x in reduced.items() if x<=16 and keys[j]['all_raw_zero']]
        prefix='15_95_29_F%02d'%len(reduced)
        if term:prefix+='_L12'
        target=ROOT/'exports'/(prefix+'_'+name+'.npz')
        if not target.exists():shutil.copyfile(origin,target)
        assert sha(target)==sha(origin)
        files[target.name]=dict(origin=str(origin.relative_to(ROOT)),sha256=sha(target),reduced=reduced,
          deep=deep,terminal=term,screen={k:r[k] for k in ('e1_mHa','e2_mHa','lambda_eff','E_gap','Lambda')})
        print(target.name,reduced,term)
    assert set(files)=={p.name for p in (ROOT/'exports').glob('*.npz')}
    save(ROOT/'selection.json',files)
if __name__=='__main__':main()
