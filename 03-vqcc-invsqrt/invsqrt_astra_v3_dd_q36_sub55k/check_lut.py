from h1_bit7_q36 import *
import h1_bit7_q36 as h1
from collections import Counter
import davio
orig=davio.tree
def checked(x,y,n):
    t=orig(x,y,n)
    def val(t):
        if t[0]=='leaf':
            z=np.zeros_like(x)
            for i,v in t[1].items():z^=(1 if i==n else ((x>>i)&1))*v
            return z
        if t[0]=='xor':
            _,j,inv,a,b=t
            return val(a)^(val(b)*(((x>>j)&1)^inv))
        j,a,b=t
        return np.where((x>>j)&1,val(b),val(a))
    z=val(t)
    print('tree',n,len(x),(z!=y).sum(),flush=True)
    assert np.array_equal(z,y)
    return t
davio.tree=checked
cfg=json.loads(Path(sys.argv[1]).read_text())
h,vals=correction(cfg)
P=np.unique(np.load(ROOT/'frontend_5.npz')['P'])
for b in [(0,2),(2,3),(5,4)]:
    lo,w=b
    net=offset_net(vals,*b)
    c=K.Circ(n_fixed=31+w);c.cap=36
    T=list(range(13));targets=list(range(13,13+w))
    offset(c,T,net,targets,list(range(18,31)))
    sim=K.Sim(8192,36,seed=12)
    sim.set_word(T,np.arange(-4096,4096)&8191)
    sim.run(c.ops)
    bad=np.flatnonzero(sim.get_word(targets)!=((vals>>lo)&((1<<w)-1)))
    print('offset',b,'bad',len(bad),bad[:8],flush=True)
P=P.astype('i8');C=((P&63)+h[(P+2**18)>>6])>>6
L=(P+h[(P+2**18)>>6])&63;T=P>>6
for j,net in enumerate(carry_tables(h,P)):
    t=[T,T+(C&~7),T+(C&~7),T+C][j]
    c=K.Circ(n_fixed=33);c.cap=36
    apply_carry(c,list(range(13)),list(range(13,19)),19,net,[20,21],list(range(22,29)))
    sim=K.Sim(len(P),36,seed=11)
    sim.set_word(list(range(13)),t&8191);sim.set_word(list(range(13,19)),L);sim.set_word([19],C&1)
    sim.run(c.ops)
    bad=np.flatnonzero(sim.get_word([20,21])!=((C>>(3 if j<2 else 1))&3))
    print('carry',j,'bad',len(bad),bad[:8],flush=True)
