# SPDX-License-Identifier: Apache-2.0
from helpers import *
if psutil.cpu_count()>6:psutil.Process().cpu_affinity([6])
psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS)
from collections import Counter
import itertools
def main():
    report=json.loads((res/'frontier.json').read_bytes())['VERIFIED']
    rows=report['additional_proofs']+[json.loads(s) for s in (res/'frontier.jsonl').read_text().splitlines()]
    assert len(rows)==136
    buf=[' '.join(map(str,[j,x['k'],x['excluded_by'] if x['excluded_by'] is not None else -1,*[v for u in x['terms']for v in u]]))for j,x in enumerate(rows)]
    path=tmp/'cases18.txt';path.write_text('\n'.join(buf)+'\n')
    exe=tmp/'recheck18.exe'
    cost=run(*flags,'-O2',chair/'recheck18.cpp','-o',exe,timeout=600)
    out=res/'recheck18.txt'
    with out.open('w')as f:sp.run([exe,path],cwd=root,stdout=f,timeout=600,check=True)
    records=out.read_text().splitlines();assert len(records)==len(rows)
    unknown=[];reasons=Counter();new=[];kinds=Counter()
    for pos,(row,r)in enumerate(zip(rows,records)):
        j,k,depth,axis,why,*s=map(int,r.split())
        assert j==pos and k==row['core_size']
        if row['excluded_by']is not None:assert depth==0 and axis==row['excluded_by']and why==1
        if not why:unknown.append(row);continue
        assert len(s)==2*depth
        reasons[f'depth{depth}_rule{why}']+=1
        if row['excluded_by']is None:new.append(dict(id=j,parent=row['parent'],k=row['k'],mask=row['mask'],mode=axis,method=why,cuts=s))
    dest=res/'open18.jsonl'
    dest.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in unknown),encoding='utf-8',newline='\n')
    seen=set();sets=0
    for line in (res/'wider.tsv').read_text().splitlines()[1:]:
        pid,k,rep,mask,v=map(int,line.split())
        if v==-1 and any(x['parent']==pid and x['mask']==mask for x in unknown):continue
        assert v<0
        kinds[k]+=1
        ids=[i for i in range(42)if mask>>i&1]
        for omit in itertools.combinations(ids,k-14):
            seen.add((pid<<42)|(mask^sum(1<<j for j in omit)))
    result=dict(independent=len(report['additional_proofs']),checked=len(rows),reasons=reasons,closed_late=new,open=len(unknown),distinct_14=len(seen),certified_local=kinds,
        open_by_size=Counter(x['k']for x in unknown),open_sha=sha(dest),cost=cost)
    print(result)
    save(res/'wider_final.json',dict(VERIFIED=result))
if __name__=='__main__':main()
