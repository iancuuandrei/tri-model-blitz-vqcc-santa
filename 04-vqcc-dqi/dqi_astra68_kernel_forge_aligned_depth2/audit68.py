"""Classify every charged source site. CNOT changes on live values are accounted
for by subspace IDs. Nonlinear writes are independent atoms in this audit."""
import safety
from pathlib import Path
import json,csv,itertools,collections
from collections import Counter,defaultdict
from itertools import groupby,combinations
def canon(L):
    piv={}
    for x in L:
        while x:
            k=x.bit_length()-1
            if k not in piv:piv[k]=x;break
            x^=piv[k]
    for k in sorted(piv):
        for j in piv:
            if j>k and (piv[j]>>k)&1:piv[j]^=piv[k]
    return tuple(sorted(piv.values()))
class Graph:
    def __init__(self):
        self.ids={}
        self.edges=defaultdict(list)
        self.index=defaultdict(set)
        self.recs=[]
    def add(self,x,y,i,event,j):
        a,b=[self.ids.setdefault(t,len(self.ids))for t in (x,y)]
        self.index[a].add(b);self.index[b].add(a)
        self.edges[tuple(sorted([a,b]))].append((i,event,j))
        self.recs.append((i,event,j,a,b))
    def info(self):
        squares=set()
        for x,N in self.index.items():
            for y,z in combinations(N-{x},2):
                for t in (self.index[y]&self.index[z])-{x,y,z}:
                    sq=tuple(sorted(tuple(sorted(e)) for e in [(x,y),(x,z),(t,y),(t,z)]))
                    squares.add(sq)
        self.squares=squares
        examples=[]
        for sq in sorted(squares)[:12]:examples.append([self.edges[k][:4] for k in sq])
        return dict(leaves=len(self.recs),distinct_subspaces=len(self.ids),unique_edges=len(self.edges),
          reused_vertices=sum(len(x)>1 for x in self.index.values()),stars=sum(len(x)*(len(x)-1)//2 for x in self.index.values()),
          max_neighbors=max((len(v)for v in self.index.values()),default=0),rectangles=len(squares),examples=examples)
def audit():
    paths=json.load(open('paths.json'))
    cnt=Counter();groups=Counter();again=Counter();n=0;ali=Counter()
    cores=Counter();known=Counter()
    graphs=defaultdict(Graph)
    fh=open('products.jsonl')
    f=open('sites.csv','w',encoding='utf8',newline='')
    sites=csv.writer(f)
    sites.writerow('id stage T_begin T_end Q_free B_live guarded kernel x y targets x_space y_space field_leaves left_leaf_spaces right_leaf_spaces a j kind r source_path'.split())
    fw=open('other.csv','w',encoding='utf8',newline='');other=csv.writer(fw);other.writerow(['stage','path','T','op','free','conditional'])
    pl=defaultdict(Counter)
    gidx=-1
    for i,it in groupby(open('gates.tsv'),key=lambda s:int(s.split('\t',4)[3])):
        if i==-1:
            for l in it:
                event,s,b,p,k,g,c,*rest=l.split()
                assert int(event)==n
                n+=1;cnt[s]+=1
                again[(s,paths[int(k)],g,int(b),int(c))]+=1
            continue
        p=json.loads(next(fh));s=p['stage'];a=p.get('align',{})
        assert i==p['i']==gidx+1;gidx=i
        t=p['T'];g=[]
        for l in it:
            e,st,b,i0,k,op,cd,u,v,w,x,y,z=l.split()
            assert int(e)==n and st==s and int(b)==p['free'] and op=='0'
            g.append((int(x,16),int(y,16)))
            n+=1;cnt[s]+=1
        assert p['start']+t==n and len(g)==t
        if t==166:ali[s,p['free'],a['kind']]+=1
        dual=t==42 and 'quotient_phase62.py' in p['path']
        label='dual64' if dual else {42:'mul12',84:'endpoint',99:'ext99',166:'aligned',186:'triple62',153:'jet153',15:'mul64',9:'mul16'}[t]
        groups[s,label,p['free']]+=1;cores[label]+=1
        L=canon(p['xf']);R=canon(p['yf'])
        assert len(L)==len(p['x']) and len(R)==len(p['y'])
        wr=graphs['word']
        wr.add(L,R,i,p['start'],len(L))
        fl='';left=[];right=[]
        if t in (166,42,84,99,15,9,153):
            width,step={166:(3,6),42:(3,6),84:(3,6),99:(4,9),9:(4,9),153:(4,9),15:(2,3)}[t]
            fl='GF'+str(1<<width)
            sub=graphs[fl]
            for j in range(124 if t==166 else 0,t,step):
                x,y=map(canon,zip(*g[j:j+step]))
                assert len(x)==len(y)==width
                sub.add(x,y,i,p['start']+j,j)
                left.append(sub.ids[x]);right.append(sub.ids[y])
                pl[s][fl]+=1
        sites.writerow([i,s,p['start'],n,p['free'],p['B'],p['guard'],label,*[' '.join(map(str,p[k]))for k in 'xyt'],wr.ids[L],wr.ids[R],fl,' '.join(map(str,left)),' '.join(map(str,right)),*[a.get(k,'')for k in ('a','j','kind','r')],p['path']])
    assert not fh.readline() and n==326536 and gidx==4498
    for (s,path,g,free,c),w in sorted(again.items()):other.writerow([s,path,w,('ccx','ccz','cswap')[int(g)],free,c])
    f.close();fw.close()
    with open('allocations.csv','w',newline='')as f:
        d=csv.writer(f);d.writerow(['stage','kernel','free','calls'])
        for key,v in sorted(groups.items()):d.writerow([*key,v])
    data=dict(calls=gidx+1,source_T=n,custom_T=sum(again.values()),raw_stages=cnt,by_kernel=cores,aligned=[[*k,v]for k,v in sorted(ali.items())],leaves=pl,graph={k:v.info() for k,v in graphs.items()})
    assert sum(ali.values())==360
    print('ledger and rectangles',n,{k:w['rectangles']for k,w in data['graph'].items()})
    with open('rectangles.csv','w',newline='')as f:
        out=csv.writer(f);out.writerow(['field','site_ids','T_begin','T_end','edges'])
        for k,sub in graphs.items():
            for sq in sorted(sub.squares):
                pr=sorted((i,b,z)for e in sq for i,b,z in sub.edges[e])
                out.writerow([k,' '.join(str(i)for i,_,_ in pr),min(t for _,t,_ in pr),max(t for _,t,_ in pr),json.dumps([sub.edges[e] for e in sq])])
    Path('audit.json').write_text(json.dumps(data,indent=2)+'\n')
    with open('opportunities.csv','w',newline='')as f:
        out=csv.writer(f);out.writerow(['field','product_id','T_begin','leaf_offset','left_id','right_id','left_neighbors','right_neighbors','previous_gap_T','next_gap_T'])
        for k,sub in graphs.items():
            clock={}
            positions=[set()for _ in sub.recs]
            for order in [range(len(sub.recs)),range(len(sub.recs)-1,-1,-1)]:
                prev={}
                for j in order:
                    i,b,o,u,v=sub.recs[j]
                    dist=min((abs(b-prev[z])for z in [u,v] if z in prev),default=-1)
                    if j not in clock:clock[j]=dist
                    elif dist>=0 or clock[j]>=0:out.writerow([k,i,b,o,u,v,len(sub.index[u]),len(sub.index[v]),clock[j],dist])
                    prev[u]=prev[v]=b
if __name__=='__main__':audit()
