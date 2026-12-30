# SPDX-License-Identifier: Apache-2.0
from loader import *
def extend(A):
    tag=f'k10_A{A}'
    base=json.loads(Path('proofs/k10_A1406.json').read_text())
    idx,_=address(1024,A)
    assert np.array_equal(idx[:1024],np.arange(1024))
    details=[];parts=[];words=[]
    for rec in base['details']:
        key=rec['key'];f=np.load('fixtures/'+key+'.npz')
        raw=Path('kmb/'+key+'.kmb').read_bytes()
        x=f['prev'][idx];y=f['nxt'][idx]
        new,record=check(key.replace('1406',str(A)),decode_kmb(raw)[1],x,y,rec['extra'])
        assert raw==new
        details.append(record);parts.append(new);words.append(y)
    verify(tag,details,parts,words)
def correction(delta,offset,nb=6):
    # (not a[10]) & ... & (not a[6]), followed by all 63 nonconstant gated low monomials.
    e=Emit153();e.nb=offset;stack=[]
    high=(1<<10)^(1<<128)
    for i in reversed(range(nb,10)):
        bit=(1<<i)^(1<<128)
        t=e.scratch(high,bit,'select');stack.append((t,high,bit));high=1<<t
    mon=[high]
    for j in range(1,1<<nb):
        u=mon[j&(j-1)];v=j&-j
        t=e.scratch(u,v,'prefix');stack.append((t,u,v));mon.append(1<<t)
    a=delta.copy()
    for b0 in range(nb):
        ix=np.flatnonzero((np.arange(len(a))>>b0)&1);a[ix]^=a[ix^(1<<b0)]
    for v,row in zip(mon,a):
        e.lin(v,sum(int(z)<<(7*j) for j,z in enumerate(row)))
    for t,u,v in reversed(stack):e.undo(t,u,v)
    assert len(e.free)==82
    return e.ops
def prefix():
    from emit import fixture
    rng=np.random.default_rng(2160)
    A=1473
    source=fixture(A,profiles[16]);next(source);_,x,y,meta=next(source)
    raw,ctl,_=compile_47_v10(x,y,mode='planted',max_ccz=0,n_gl11=0,plans_filter=['8+7_closed'])
    simple,strict,_=compile_47_v10(x,y,mode='strict',max_ccz=0,n_gl11=0,plans_filter=['8+7_closed'])
    # Link the control, its reversal, and a fresh arbitrary prefix at both endpoints.
    prepare,_,_=compile_47_v10(np.zeros_like(x),x,mode='strict',max_ccz=0,n_gl11=0,plans_filter=['8+7_closed'])
    parts=[];details=[];words=[]
    def add(key,op,prev,nxt):
        data,info=check('prefix_'+key,op,prev,nxt,dict(exempt_banks=4 if key=='exempt' else 0))
        parts.append(data);details.append(info);words.append(nxt)
    add('prep',decode_kmb(prepare)[1],np.zeros_like(x),x)
    add('planted',decode_kmb(raw)[1],x,y)
    strictops=decode_kmb(simple)[1]
    add('strict',strictops,y,x)
    xx=x.copy();yy=y.copy()
    xx[:64]=rng.integers(128,size=(64,5),dtype='u1')
    yy[:64]=rng.integers(128,size=(64,5),dtype='u1')
    add('change',correction((x^xx)[:64],0),x,xx)
    op=strictops+correction((x^y^xx^yy)[:64],sum(p[0]=='HMR' for p in strictops))
    add('exempt',op,xx,yy)
    verify('prefix',details,parts,words)
    g.safe_dump_json('prefix_cost.json',dict(A=A,matched_planted=ctl,matched_strict=strict,correction=67,net=details[-1]['ccx']-details[1]['ccx']))
if __name__=='__main__':
    for job in sys.argv[1:]:
        if job=='prefix':prefix()
        else:extend(int(job))

