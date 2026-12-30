from grouping import *
from netbank import code
from netbase import care
from parity import make_opts
def restricted(edges,goal,group,allsol=False):
    edges=[tuple(e) for e in edges]
    raw=make_opts(edges,len(group))
    opts=[]
    for k,target in enumerate(goal):
        viable=[]
        seen=set()
        for mask,p in enumerate(raw):
            if any(y!=-1 and target[y]!=i for i,y in enumerate(p) if target[y]!=-1):continue
            state=[x for x in target];mk=0
            for i,(a,b) in enumerate(edges):
                if mask>>i&1:
                    if state[a]!=-1 or state[b]!=-1:mk|=1<<i
                    state[a],state[b]=state[b],state[a]
            if k not in (1,8,9) and mk in seen:continue
            viable.append((mask,mk));seen.add(mk)
        if not viable:return
        opts.append(dict(viable))
    full={}
    for i in opts[1]:
        for j in opts[8]:
            if (i^j) in opts[9]:full[opts[1][i],opts[8][j],opts[9][i^j]]=(i,j,i^j)
    if not full:return
    for o in product(*[opts[k] for k in range(2,8)]):
        for i,j,z in full.values():
            masks=(0,i,*o,j,z)
            yield [(group[a],group[b],sum(((m>>t)&1)<<k for k,m in enumerate(masks))) for t,(a,b) in enumerate(edges)]
def base(row):
    head=[]
    for i,j,m in row['first']:
        v=((m>>1)^(m>>8)^(m>>9))&1
        if v:
            if i>=2:m^=512
            elif i>=3:m^=256
            else:return None
        head.append((i,j,m))
    return head
def main():
    db=json.load(open('small_groups.json'))['data']
    items={}
    for line in open('six_groups_out.txt'):
        i,d,*es=map(int,line.split())
        row=db[str(i)]
        if row['n']!=11 or row['left']==list(range(0,11,2)):continue
        head=base(row)
        if head is None:continue
        items.setdefault(i,[]).append([(e//16,e%16) for e in es])
    counts={}
    print('different groupings',len(items))
    with open('novel.txt','w') as f:
        for i,ls in items.items():
            row=db[str(i)]
            g=[v for e in row['solutions']for v in restricted(e,row['ru'],row['right'])]
            if not g:continue
            h=base(row);count=0
            for edge in ls:
                for v in restricted(edge,row['lu'],row['left']):
                    for w in g:
                        net=h+v+w;care(net)
                        f.write(' '.join(map(str,code(net)))+'\n')
                        count+=1
            if count:print(i,count,flush=True)
            counts[i]=count
    print('count',sum(counts.values()),peak())
if __name__=='__main__':main()
