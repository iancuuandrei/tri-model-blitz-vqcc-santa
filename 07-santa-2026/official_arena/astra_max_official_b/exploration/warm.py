from stats import *
seed=root.parent.parent/'results'/'official'/'sub_official_fused_v1.csv'
def readprogs(file=seed):return {p['id']:json.loads(p['program']) for p in csv.DictReader(open(file))}
def show(prog,s,t):
 r=[*s]+[None]*(48-len(s))
 for k,(op,i,j,h) in enumerate(prog):
  a,b=r[i],r[j];v=eval(f'{a}{"//" if op=="/" else op}{b}');r[h]=v
  print(f"{k:3} {a}{op}{b}={v}",'!' if v in t else '')
if __name__=="__main__":
 P=readprogs()
 groups=collections.defaultdict(list)
 for i,s,t,l,f,d in puzzles():
  g=('tiny' if l<=16 else 'med' if len(t)<28 else 'ind' if max(s)>34 else 'mul' if t[0]<10**6 else 's/m') +str((max(t).bit_length()+3)//10)
  groups[g].append((len(P[i]),len(t),i))
 for g,a in sorted(groups.items()):print(g,len(a),sum(x[0] for x in a),round(sum(x[0] for x in a)/sum(x[1] for x in a),2),sorted(a)[len(a)//2])
 for i,s,t,l,f,d in list(puzzles())[:1]:show(P[i][:80],s,t)
