"""Independent address-sliced replay of serialized traces, all measurements symbolic."""
from common import *
from grid import csvsave
import gzip
import v7_tools as v7
from itertools import product
def bitvec(x):return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')
def state(w):
    a=np.arange(len(w))
    return ([bitvec((a>>j)&1) for j in range(11)]+
            [bitvec((v>>j)&1) for v in w.T for j in range(7)]+[0]*(117-7*w.shape[1]))
def replay(ops,x,y,mask,public):
    s=x.copy();r=[]
    for name,*args in ops:
        if name=='HMR':
            t,b=args
            if t<public or b!=len(r):return False
            r.append(s[t]);s[t]=0
        elif name=='CZ':
            a,b,k=args
            if a==b:return False
            r[k]^=s[a]&s[b]
        elif name=='Z':
            a,k=args;r[k]^=s[a]
        elif name in ['X','CX','CCX']:
            if len(set(args))!=len(args):return False
            w=mask
            for a in args[:-1]:w&=s[a]
            s[args[-1]]^=w
        else:return False
    return s==y and all(t==0 for t in r)
def verify(f):
    b=gzip.decompress(f.read_bytes());z=json.loads(b);m=z['meta'];o=z['ops']
    d=np.load(str(f).removesuffix('.json.gz')+'.npz',allow_pickle=False)
    w0,w1=d['prev'],d['post'];n,j=w0.shape
    assert (m['A'],m['J'])==(n,j) and np.all((d['cur']==w1)|d['holes'])
    used=[]
    for op,*q in o:
        used.extend(q[:-1] if op in ['Z','CZ','HMR'] else q)
    assert max(used)+1==m['nq']<=128 and min(used)>=0
    assert len(o)==m['ops'] and sum(v[0]=='CCX' for v in o)==m['ccx']
    assert sum(v[0]=='HMR' for v in o)==m['hmr']
    x=state(w0);y=state(w1);mask=(1<<n)-1;pub=11+7*j
    assert replay(o,x,y,mask,pub) and replay(o,y,x,mask,pub)
    # Force three independently visible errors.
    assert not replay(o+[['X',11]],x,y,mask,pub)
    assert not replay(o+[['X',127]],y,x,mask,pub)
    assert not replay(o+[['Z',0,0]],x,y,mask,pub)
    assert not replay(o+[['X',0]],y,x,mask,pub)
    return dict(file=str(f),addresses=n,J=j,ccx=m['ccx'],q=m['nq'],hmr=m['hmr'],mutations=4,gate_sha=hashlib.sha256(b).hexdigest())
def stress():
    # All 32 sign assignments, every canonical word in every slot and extreme dead branches.
    report={}
    for name in ['R11B','B28','R11','R14']:
        e=v7.tree('max_followers',name)
        rng=np.random.default_rng(791)
        q=rng.integers(-32,32,size=(64,75))
        for j in range(75):q[:,j]=rng.permutation(np.arange(-32,32))
        q=np.vstack((q,np.zeros((1,75),int),np.full((1,75),-32)))
        q=np.tile(q%128,(32,1))
        g=((np.arange(32).repeat(66)[:,None]>>np.arange(5))&1)
        w,sign=v7.sign_rewrite(q,e,g)
        err=float(np.max(abs(decode(w,e)-sign[:,None]*decode(q,e))))
        assert err<1.e-13 and not np.any((q^w)&63)
        report[name]=dict(rows=len(q),max_vector_error=err,all32=True)
    for case in ['B28','R11B']:
        for r in [6,8,10]:
            z=np.load(f'tests/{case}_tree_max_followers_r{r}.npz')
            q=z['angle_words'];e=z['tree_edges'];P=z['P']
            label=np.zeros((len(q),15),'u2')
            for j in range(5):
                for b in range(6):label^=((q[:,j::5].astype('u2')>>b)&1)*P[j,b]
            assert np.array_equal(label[:,1:],z['common'][:,None]^z['label_bank'][:,np.arange(len(q))//16].T)
            rows=v7.modes(q)
            assert np.all(rows[2:,0]==30-r)
    return report
if __name__=='__main__':
    rows=[verify(f) for f in sorted(Path('circuits').glob('*.json.gz'))]
    csvsave('results/prototype_replay.csv',rows)
    rec=dict(traces=len(rows),mutations=sum(r['mutations'] for r in rows),directional_cases=sum(2*r['addresses'] for r in rows),
             sign=stress(),peak_rss=check())
    print(rec,flush=True);save('results/prototype_replay.json',rec)
