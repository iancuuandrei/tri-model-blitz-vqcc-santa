"""Continue only productive prior seeds. No reference is used to prioritize."""
from bounded import *
a=read('start.csv');w=read('latejoint.csv');fresh=read('refine1.csv')
ids=[i for i in P if len(w[i])>=60 and len(w[i])<len(a[i])]
ids.sort(key=lambda i:(len(w[i])-len(a[i]),-len(w[i])))
print('continuing warm',len(ids),flush=True)
solve(w,ids,'focus','reheat',1.64,3,452045)
d=read('focus.csv')
with open('fresh_build.csv') as f:structured={r['id'] for r in csv.DictReader(f) if int(r['products'])}
near=[i for i in structured if len(fresh[i])>19 and len(fresh[i])<=len(d[i])+3]
near.sort(key=lambda i:(len(fresh[i])-len(d[i]),i))
print('continuing fresh',len(near),flush=True)
solve(fresh,near,'frfocus','reheat',1.1,3,6105882)
