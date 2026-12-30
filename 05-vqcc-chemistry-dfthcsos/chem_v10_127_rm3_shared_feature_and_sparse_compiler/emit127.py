# SPDX-License-Identifier: Apache-2.0
"""Strict XOR gate writer, symbolic truth/phase proof and unmodified native checks."""
from safe127 import *
import kickmix as km
from dfthcsos.scoreinfra import circuits as c
from features127 import vecs,lin,features,monomials
import io,time,gc
class Emit:
    def __init__(self,j):
        self.j=j;self.first=11+7*j
        self.free=list(range(127,self.first-1,-1));self.ops=[];self.count={}
    def alloc(self):return self.free.pop()
    def ccx(self,u,v,d,name):
        assert len({u,v,d})==3
        self.ops.append(('CCX',u,v,d));self.count[name]=self.count.get(name,0)+1
    def cx(self,u,d):
        assert u!=d
        self.ops.append(('CX',u,d))
    def add(self,mask,d):
        for i in each(mask):self.cx(i,d)
    def x(self,d):self.ops.append(('X',d))
    def fan(self,u,output): 
        for j in each(output):self.cx(u,11+j)
    def release(self,t,u,v):
        self.ops.extend([('HMR',t),('CZ',u,v)])
        self.free.append(t)
    def feature(self,u,v,stage):
        d=self.alloc();self.ccx(u,v,d,stage)
        return d
    def header(self):
        rows=[]
        for i in range(self.j+1):
            name=f'word_{i-1}' if i else 'selection'
            for q in (range(11) if not i else range(4+i*7,11+i*7)):
                rows.append(f'APPEND_TO_REGISTER q{q} r{i}')
            rows.append(f'REGISTER r{i} "{name}"')
        return rows
    def make(self):
        assert sorted(self.free)==list(range(self.first,128))
        rows=self.header()
        for code,*q in self.ops:
            suf={'HMR':' b0','CZ':' if b0','Z':' if b0'}.get(code,'')
            rows.append(code+''.join(f' q{v}' for v in q)+suf)
        return km.Circuit('\n'.join(rows)+'\n')
def proof(ops,expected):
    a,j=expected.shape; stop=11+7*j
    # bits above the 2048-address domain are independent formal input-word variables.
    mask=(1<<2048)-1
    regs=vecs(2048)+[1<<(2048+t) for t in range(7*j)]+[0]*(128-stop)
    orig=regs.copy();phase=0;measures=0
    for op,*q in ops:
        if op=='CX':regs[q[1]]^=regs[q[0]]
        elif op=='X':regs[q[0]]^=mask
        elif op in ['CCX','CZ']:
            u,v=q[:2]
            assert u!=v and (regs[u]|regs[v])<=mask,'word control'
            if op=='CCX':regs[q[2]]^=regs[u]&regs[v]
            else:phase^=regs[u]&regs[v]
        elif op=='Z':phase^=regs[q[0]]
        elif op=='HMR':
            assert not phase and q[0]>=stop and regs[q[0]]<=mask,'phase'
            phase=regs[q[0]];regs[q[0]]=0;measures+=1
        else:raise ValueError(op)
    assert not phase,'phase'
    assert regs[:11]==orig[:11] and not any(regs[stop:]),'scratch'
    for k in range(7*j):
        d=regs[k+11]^orig[k+11]
        assert d<=mask and d&((1<<a)-1)==pack((expected[:,k//7]>>(k%7))&1),'word'
    return measures
def decode(z):
    out=[]
    for line in str(z).splitlines():
        op,*args=line.split()
        if op in ['REGISTER','APPEND_TO_REGISTER']:continue
        assert op in ['X','CX','CCX','HMR','CZ','Z']
        if op in ['CZ','Z']:assert args[-2:]==['if','b0'];args=args[:-2]
        if op=='HMR':assert args.pop()=='b0'
        out.append((op,*(int(v[1:]) for v in args)))
    return out
def verify(name,e,words,details,shots=8):
    t0=time.perf_counter();a,j=words.shape;assert e.j==j
    dest=Path('kmb')/name
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/'angle_k_0.kmb'
    z=e.make()
    with file.open('wb') as f:z.to_file(f,format='kmb')
    z,=c.load_circuits(file)
    ops=decode(z);assert ops==e.ops
    hmr=proof(ops,words)
    assert hmr>0
    meta=c.circuit_costs([z])[0]
    assert meta['num_qubits']<=128 and meta['max_magic']==sum(e.count.values())
    mutants={}
    for mut,mo in [('word',ops+[('X',11)]),('selection',ops+[('X',0)]),('scratch',ops+[('X',e.first)]),('phase',ops+[('HMR',e.first),('CZ',0,1)]),('public_control',ops+[('CCX',11,0,e.first)])]:
        try:proof(mo,words)
        except AssertionError as exc:mutants[mut]=str(exc)
        else:raise AssertionError(mut)
    # Native rejection controls. Output corruption must be caught by expected-table comparison.
    if name.startswith('rm_1588_055') or name in ('n_1588_5_06','s_prefix_900'):
        for mut,code in [('phase',('CZ',0,1)),('scratch',('X',e.first)),('word',('X',11))]:
            if mut=='phase':e.ops.append(('HMR',e.first))
            e.ops.append(code)
            m=e.make()
            e.ops.pop()
            if mut=='phase':e.ops.pop()
            # A measurement of zero in X has independent random outcome.
            try:bad,_,_=c.recover_words_from_circuits([m],num_vectors=a,num_angles=j,shots_per_address=2,seed=1271)
            except c.InvalidCircuits as exc:
                assert mut!='word'
                mutants['native_'+mut]=str(exc)
            else:
                assert mut=='word' and not np.array_equal(bad,words)
                mutants['native_word']='mismatch'
    h=sha(file);sim=[]
    assert 64%shots==0
    for i in range(64//shots):
        seed=c.initial_seed(h,'127-'+str(i))
        got,layout,tot=c.recover_words_from_circuits([z],num_vectors=a,num_angles=j,shots_per_address=shots,seed=seed)
        assert np.array_equal(got,words) and layout.brot==7 and layout.batch_size==j
        assert tot==2*meta['max_magic'],(name,tot,meta)
        sim.append(dict(seed=hex(seed),shots=shots,two_way=tot))
    np.save(dest/'target.npy',words)
    result=dict(name=name,status='VERIFIED',A=a,J=j,ccx=meta['max_magic'],categories=e.count,Q=meta['num_qubits'],hmr=hmr,z_pow=0,stats=meta,shots_each_direction=64,shots_total=128*a,errors=0,sha256=h,path=file.as_posix(),uint8_sha=digest(words.astype('u1').tobytes()),mutants=mutants,native=sim,details=details,seconds=time.perf_counter()-t0,peak=peak())
    save(dest/'receipt.json',result)
    print(name,result['ccx'],result['Q'],e.count,round(result['seconds'],2),peak(),flush=True)
    gc.collect()
    return result
def polynomial(j,desc,masks):
    e=Emit(j)
    assert desc[:67]==monomials([0,1,2])
    pairs={};cl=[]
    for f,fan in zip(desc,masks):
        if not f:
            for t in each(fan):e.x(11+t)
        elif len(f)==1:e.fan(f[0].bit_length()-1,fan)
        elif len(f)==2:
            u,v=[m.bit_length()-1 for m in f]
            q=e.feature(u,v,'quadratic');pairs[u,v]=q;cl.append((q,u,v))
            e.fan(q,fan)
        else:
            # First two linear forms give a quadratic in the cached basis.
            part=0
            for u in each(f[0]):
                for v in each(f[1]):
                    part^=1<<(u if u==v else pairs[tuple(sorted((u,v)))])
            v=next(each(f[2])); extra=f[2]^(1<<v)
            # Choose a quadratic pivot and prepare it before changing the linear control.
            u=next(k for k in each(part) if k>=e.first)
            part^=1<<u
            e.add(part,u);e.add(extra,v)
            d=e.feature(u,v,'cubic');e.fan(d,fan);e.release(d,u,v)
            e.add(extra,v);e.add(part,u)
    for rec in reversed(cl):e.release(*rec)
    return e
def rm(a,d):
    rng=np.random.default_rng(127000+a+d)
    ts=monomials([3]);rng.shuffle(ts)
    desc=monomials([0,1,2])+ts[:d-55]
    masks=list(map(int,rng.integers(1,1<<35,size=len(desc))))
    words=np.zeros((a,5),'u1')
    for f,m in zip(features(a,desc),masks):
        b=np.unpackbits(np.frombuffer(f.to_bytes((a+7)//8,'little'),dtype='u1'),bitorder='little')[:a]
        for j in range(5):words[:,j]^=b*((m>>(7*j))&127)
    return verify(f'rm_{a}_{d:03}',polynomial(5,desc,masks),words,dict(D=d,cubic_subset=desc[67:],width=56 if d>55 else 55))
def real_poly(a,d,k):
    obj=json.loads(Path(f'fits/{a}_{d}.json').read_text())
    desc=[tuple(v) for v in obj['features']]
    coef=[int(v,16) for v in obj['coefficients']]
    masks=[0]*len(desc)
    for j in range(5):
        for b in range(6):
            idx=75*(5-b)+5*k+j
            code=coef[idx]^(coef[idx-5] if k else 0)
            for i in each(code):masks[i]^=(3 if b==5 else 1)<<(7*j+b)
    allw=np.load(f'fits/{a}_{d}.npy')
    w=allw[:,5*k:5*k+5].copy()
    if k:w^=allw[:,5*k-5:5*k]
    assert np.all((w>>6)==((w>>5)&1))
    return verify(f'real_{a}_{d}_{k:02}',polynomial(5,desc,masks),w,dict(D=d,k=k,active=sum(bool(m) for m in masks[12:])))
if __name__=='__main__':
    for a in [1588,1219]:
        for d in [55,120,150,165,175,180,220]:rm(a,d)
    for a in [1588,1501]:
        for k in range(15):real_poly(a,180,k)
