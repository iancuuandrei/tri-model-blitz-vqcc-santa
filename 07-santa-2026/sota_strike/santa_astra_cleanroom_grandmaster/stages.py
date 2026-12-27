from admit import *
from collections import defaultdict
def fresh():
    scores=[]
    by=defaultdict(list)
    for i,p,m in records(Path('fresh.raw')):
        replay(i,p)
        by[i].append(p)
        scores.append(len(p))
    print(len(scores),'fresh programs, aggregate',sum(scores),'counts',min(scores),max(scores))
    assert len(by)==128 and all(len(a)==2 for a in by.values())
    # At most 512 value slots, keep space for uphill moves
    with open('fresh.jobs','w',encoding='utf8',newline='\n') as f,open('fresh_lengths.csv','w',newline='') as h:
        w=csv.writer(h,lineterminator='\n');w.writerow(['id','structured','randomized','seed','numeric_target'])
        for i,programs0 in by.items():
            w.writerow([i,*map(len,programs0),len(seed[i]),target[i]])
            for j,p in enumerate(programs0):
                if len(p)>485:continue
                print('J',i,1,913524+int(i[-4:])*7919+j,len(p),file=f)
                for x in p:print(*x,file=f)
    print('jobs',sum(l[0]=='J' for l in open('fresh.jobs')))
def prep(name,seq):
    best=merge(seq,name)
    ids=sorted(best,key=lambda i:(target[i]-len(best[i]),-gap[i],i))
    ids=[i for i in ids if len(best[i])>target[i]]
    writeblocks(name+'.jobs',ids,best,'j',4420123)
    writeblocks(name+'.pfmt',ids,best,'p')
    writeblocks(name+'.cases',ids,best,'c')
    # Estimate marginal gains by puzzle size in first pass.
    cold={}
    for l in open('cool.log'):
        a=l.split()
        if len(a)==10 or len(a)==9:
            cold[a[0]]=tuple(map(int,a[1:4]))
    for lo,hi in [(0,80),(80,140),(140,180),(180,210),(210,245),(245,400)]:
        sub=[i for i in ids if lo<=len(seed[i])<hi]
        print('size',lo,hi,'n',len(sub),'seed gap',sum(gap[i] for i in sub),'saved',sum(len(seed[i])-len(best[i]) for i in sub),'raw',sum(cold[i][0]-cold[i][2] for i in sub if i in cold))
    if name=='a':
        # Stratified high-gap, small and dense. Keep the highest-gap rows first in each stratum.
        bins=defaultdict(list)
        for i in ids:bins[min(5,len(seed[i])//50)].append(i)
        q=[i for j in range(max(map(len,bins.values()))) for k,g in sorted(bins.items(),reverse=True) if j<len(g) for i in [g[j]]]
        writeblocks('heat.jobs',q,best,'j',2200051)
        writeblocks('dense.jobs',[i for i in ids if len(best[i])<190],best,'j',44068)
        writeblocks('large.jobs',[i for i in ids if len(best[i])>=190],best,'j',82451)
if __name__=='__main__':
    if sys.argv[1]=='fresh':fresh()
    else:prep(sys.argv[1],sys.argv[2:])