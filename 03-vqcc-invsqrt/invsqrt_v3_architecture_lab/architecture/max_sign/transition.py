"""Explore changing orientation instead of reconstructing q26 separately."""
from reach import np,HERE,json,bits,V,F
import core,formulae,reduced
from itertools import combinations

def graph(p,x):
    def parity(ids):
        y=0
        for i in ids:y^=1 if i<0 else x[i]
        return y
    for gate in p['gates']:x.append(parity(gate['left'])&parity(gate['right']))
    return parity(p['outputs'][0])

def geometry(addr,value):
    pairs=np.unique(2*addr+value)
    care=len(np.unique(addr))
    return [int(care),int(len(pairs)-care)]

def degree(a,v,n):
    z=np.unique(2*a+v)
    assert len(z)==len(np.unique(a))
    p={};t=bits(z&1)
    def red(b):
        while b and b.bit_length() in p:b^=p[b.bit_length()]
        return b
    for d in range(n+1):
        for m in range(1<<n):
            if m.bit_count()!=d:continue
            x=red(bits(((z>>1)&m)==m))
            if x:p[x.bit_length()]=x
        if not red(t):return dict(care=len(z),degree=d,rank=len(p))

def adder(n,C):
    c=core.Tape(36);c.free=[32,33,35,26][:C];c.live=36-C;c.tag('BM')
    core.NW.game_add(c,(['1']+V+['1'])[:n],F[:n],None,{},C)
    return c.toffolis_exp()

def quadratic(target,*groups):
    p={};names=[]
    def red(a,r):
        while a and a.bit_length() in p:
            b,bv=p[a.bit_length()];a^=b;r^=bv
        return a,r
    for group in groups:
        for d in range(3):
            for idx in combinations(group,d):
                n='*'.join(idx) or '1'
                if n in names:continue
                v=np.ones_like(target)
                for i in idx:v &= group[i]
                b,r=red(bits(v),1<<len(names))
                if b:
                    p[b.bit_length()]=(b,r)
                    names.append(n)
    y,w=red(bits(target),0)
    return dict(rank=len(p),fit=not bool(y),terms=[] if y else [x for i,x in enumerate(names) if w>>i&1])

def main():
    z=np.load(HERE/'cuts.npz')
    n=np.unique(z['div'].astype('int32')|(z['target'].astype('int32')<<7)|(z['sign'].astype('int32')<<17))
    q=n&127; y=(n>>7)&1023; s=n>>17; t=y>>9; d=257+2*q
    w=(y+(1-2*s)*d)&1023
    b=((y^(511*s))+d)&1023
    assert np.array_equal(b,w^(511*s))
    g=graph(formulae.w22,[(q>>j)&1 for j in range(6,0,-1)]+[1-s])
    h=g^s
    assert np.array_equal(b^(511*h),w^(511*g))
    t1=b>>9
    ph={f'v{j}':(q>>j)&1 for j in range(7)}
    info=dict(unique=len(n),g_gates=len(formulae.w22['gates']),
        normal_s=geometry(q|(t1<<7),s),normal_s_with_8=geometry(q|((w>>8)<<7),s),
        oriented_s=geometry(q|((b>>8)<<7),s),h=degree((q>>1)|(t1<<6),h,7),
        h_top_five=geometry((q>>2)|(t1<<5),h),
        h_table=''.join(str(int(v[0])) if len(v) else '-' for j in range(128)
              for v in [h[((q>>1)|(t1<<6))==j]]),
        join_cross=quadratic(s*h,dict(**ph,t=t,s=s),dict(**ph,t1=t1,h=h)),
        old_add=[adder(m,3) for m in [10,10,9,8,7]],new_add=[adder(m,4) for m in [10,9,8,7,6]])
    # Follow the full original upper word through its first inverse prefix row.
    # Project out bit 22. Check functional determinacy of the next frame.
    full=(((w>>1)^(511*g))|(s<<9))
    projected=(((b^(511*h))>>1)-d)&511
    full=(full-d)&1023
    assert np.array_equal(projected,(full&511)^(g<<8))
    forecasts=[]
    for row in (13,14,15,16):
        spec=reduced.SPEC[row]
        k=spec[1]
        vals=[(q>>j)&1 for j in range(7-k,7)]+[(full>>(22-row))&1]
        def parity(mask):
            v=0
            for i,a in enumerate(vals):
                if mask>>i&1:v^=a
            return v
        for j in [2,4,6]:vals.append(parity(spec[j])&parity(spec[j+1]))
        toggle=parity(spec[-1])^(spec[-1]>>len(vals))^int(row==16)
        for j in range(spec[8]):toggle ^= parity(spec[9+2*j])&parity(spec[10+2*j])
        forecasts.append(dict(row=row,with_top=geometry(q|((projected>>(21-row))<<7),toggle),
                       with_top_two=geometry(q|((projected>>(20-row))<<7),toggle),
                       all_projected=geometry(q|(projected<<7),toggle)))
        if row==16:break
        full=((full^(((1<<(22-row))-1)*toggle))>>1)
        projected=((projected^(((1<<(21-row))-1)*toggle))>>1)
        full=(full-d)&((1<<(22-row))-1)
        projected=(projected-d)&((1<<(21-row))-1)
        g^=toggle
        assert np.array_equal(projected,(full&((1<<(21-row))-1))^(g<<(20-row)))
    info['following_toggles']=forecasts
    (HERE/'transition.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':main()
