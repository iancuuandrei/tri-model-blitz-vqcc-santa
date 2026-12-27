from h1_bit7_q36 import *
from collections import Counter
cfg=json.loads(Path(sys.argv[1]).read_text())
h,vals=correction(cfg)
P=np.unique(np.load(ROOT/'frontend_5.npz')['P'])
print('rows',[(s,[bool(x) for x in l]) for s,l in row_masks(cfg)])
def desc(name,t):
    f=Counter()
    def visit(tr,d):
        if tr[0]=='leaf':
            f[d]+=1
            return
        visit(tr[1],d+1);visit(tr[2],d+1)
    visit(t[1],0)
    print(name,t[0],sum(f.values()),f)
for b in [(0,2),(2,3),(5,4)]:desc(b,offset_net(vals,*b))
for i,net in enumerate(carry_tables(h,P)):desc(i,net)
