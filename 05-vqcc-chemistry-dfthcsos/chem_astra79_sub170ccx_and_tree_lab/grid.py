from synth import *
from csv import DictWriter
def csvsave(path,rows):
    with open(path,'w',encoding='utf8',newline='') as f:
        out=DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
if __name__=='__main__':
    rows=[];start=time.perf_counter()
    for n in [1219,1346,1473,1840]:
        for J in [5,6]:
            for m in range(14,31,2):
                for M in [16,32]:
                    v=fixture(n,J,m,M)
                    o=compile_one(v,M,path=('circuits/generic_'+str(n)+'_'+str(J)+'_'+str(m)+'_'+str(M)) if (n,J,m) in [(1219,5,14),(1219,6,14),(1473,5,22),(1840,6,30)] else None)
                    assert o['m']==o['m_post']==m
                    o.setdefault('gate_sha256','')
                    rows.append(o);csvsave('results/constructive.csv',rows)
                print(n,J,m,*[i['ccx'] for i in rows[-2:]],round(time.perf_counter()-start,1),rss(),flush=True)
    save('results/grid.json',dict(peak_rss=check(),seconds=time.perf_counter()-start,count=len(rows)))
