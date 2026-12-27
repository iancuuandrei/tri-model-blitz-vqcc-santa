"""Prioritize the nontrivial clean-room rows. Use no public data for tuning."""
from bounded import *
def write_jobs(paths,output,min_n=1):
    d=shortest(*paths)
    with open(output,'w') as f:
        for i,p in d.items():
            if len(p)<min_n:continue
            replay(P[i],p);print(i,len(p),file=f)
            for x in p:print(*x,file=f)
if __name__=='__main__':
    initial=read('start.csv')
    w=shortest('joint.csv','warm2.csv','rootfix.csv')
    for tag,ids in [('long',[i for i in P if len(initial[i])>=150]),('medium',[i for i in P if 48<=len(initial[i])<150])]:
        ids=sorted(ids,key=lambda i:(len(w[i])-len(initial[i]),-len(w[i])))
        Path(tag+'.txt').write_text('\n'.join(ids))
        print(tag,len(ids),sum(len(w[i])for i in ids))
    write_jobs(['frdeep.csv'],'donor.txt')
