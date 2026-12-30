# SPDX-License-Identifier: Apache-2.0
"""Fresh windows on actual admissions at the best known ranks."""
from helpers import *
if psutil.cpu_count()>6:psutil.Process().cpu_affinity([6])
assert len(psutil.Process().cpu_affinity())==1
from witnesses import *
from aggregate import readtsv
from distance38 import canonical,analyze,prod
def main():
    records={};counts=collections.Counter();arr=[]
    for typ in ('wr12','mul12','mul24'):
        folder=res/'pilot'/(typ+'_3')
        data=folder/'accepted.dat'
        assert sha(data)==json.loads((folder/'closed.json').read_bytes())['accepted_sha']
        d,z,r=dimensions[typ]
        for l in data.read_text().splitlines():
            t,n,*v=l.split();assert t==typ
            if int(n)!=r:continue
            counts[t]+=1
            q=terms(v);assert values(t,q)==refbits[t]
            h=digest(t,q)
            if h in records:continue
            records[h]=t;arr.append((t,q))
    assert counts.total()==309
    bank=[canonical([prod(u,v)for u,v,w in a])for t,a in read('38100') if t=='mul12'][:12]
    geo=analyze([a for t,a in arr if t=='mul12'],bank)
    path=com/'admitted.txt'
    data=''.join(f'{t} 1 0 {len(a)} '+' '.join(str(v)for triple in a for v in triple)+'\n' for t,a in arr).encode()
    if path.exists():assert path.read_bytes()==data
    else:path.write_bytes(data)
    assert sha(tmp/'bench.exe')==json.loads((res/'bench_build.json').read_bytes())['exe']
    panels={};unique=set();open_cases=[]
    for sel in (0,1):
        for key in (38875,38876):
            name=f'feedback{sel}_{key}'
            assert not (res/(name+'.tsv')).exists()
            cost=run(tmp/'bench.exe',sel,98,key,name,path,timeout=240)
            stat=collections.Counter()
            for row in readtsv(name):
                i=row['pid'];t,q=arr[i]
                assert len(q)==row['before']==dimensions[t][2]
                unique.add((i,tuple(sorted(row['indices']))))
                if row['result']==-2:stat['proved']+=1
                elif row['result']==-1:stat['unknown']+=1;open_cases.append([name,row['i'],t,i,row['indices']])
                else:stat['new_rank']+=1
                stat['wide']+=int(row['ab']>13)
            assert stat['proved']+stat['unknown']+stat['new_rank']==len(arr)*5
            for t,i,j,idx,prev,out,nex in witnesses(name,arr):
                assert values(t,prev)==values(t,out) and values(t,nex)==refbits[t]
                gates(t,nex,refbits[t])
                print('RECORD',name,i,t,len(nex),flush=True)
            panels[name]=dict(cost=cost,stats=stat)
    doc=dict(VERIFIED=dict(accepted=counts,unique_orderless=collections.Counter(records.values()),unique_index_sets=len(unique),panels=panels,
             new_rank=sum(x['stats']['new_rank'] for x in panels.values()),unknowns=open_cases,sha256=sha(path),geom42=geo))
    print(counts,doc['VERIFIED']['unique_orderless'],len(unique),len(open_cases),geo)
    save(res/'feedback.json',doc)
if __name__=='__main__':main()
