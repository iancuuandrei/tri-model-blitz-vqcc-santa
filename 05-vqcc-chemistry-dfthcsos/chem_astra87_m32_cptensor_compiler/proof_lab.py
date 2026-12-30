# SPDX-License-Identifier: Apache-2.0
"""Independent legal-address words and proof harness. Stdlib only, under 35 MB RSS."""
import ctypes as ct,sys,os
assert sys.platform=='win32' and __debug__
me=ct.c_void_p(-1)
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(me,ct.c_size_t(2<<20),ct.c_size_t(32000000),4)
def peak():
    a=(ct.c_size_t*11)()
    assert ct.windll.psapi.GetProcessMemoryInfo(me,ct.byref(a),ct.sizeof(a))
    assert a[1]<35000000
    return a[1]
import random,json,hashlib,gzip,ast
from pathlib import Path
from m32_cp_compiler import *
os.chdir(Path(__file__).parent)
def save(p,rec):
    Path(p).write_text(json.dumps(rec,indent=2)+'\n',encoding='utf8')
def phys(x):
    return x^sum(((x>>(j-1))&1)<<j for j in gauge_indices())
def word(v):
    return [(v>>k)&127 for k in range(0,35,7)]
def gen_prev(A,M,randomizer,plant=()):
    prev=[]
    for a in range(A):
        h=a//M
        x=packed([randomizer.randrange(64) for _ in range(5)])
        for j,m in zip(gauge_indices(),(3,5,6,9,10)):x|=int(h&m==m)<<j
        for j,mask in zip(plant,[z for z in range(1,70) if z.bit_count()>1 and z not in (3,5,6,9,10)]):
            x=(x&~j)|j*int(h&mask==mask)
        prev.append(phys(x))
    return prev
def apply_gates(a,gates):
    for i,j in gates:a^=((a>>i)&1)<<j
    return a&31
def synthetic(A,s,L,shear,rank=91):
    R=random.Random(222*A+L+s)
    H=(A+31)//32
    prev=gen_prev(A,32,R) if s==64 else [R.getrandbits(35) for _ in range(A)]
    gates=[(1,0),(0,3),(8,2),(4,1),(10,4)] if shear else []
    masks=range(1,32) if L==31 else LOW32[:L]
    terms=[table(32,m) for m in masks]
    hi=[[R.randrange(s) for _ in range(5)] for _ in range(H)]
    lo=[0]*32
    for v in terms:
        d=packed(R.randrange(s) for _ in range(5))
        for l in ones(v):lo[l]^=d
    u=[R.getrandbits(H) for _ in range(rank)]
    v=[];w=[]
    for i in range(rank):
        m=R.randrange(1,1<<len(terms));z=0
        for j in ones(m):z^=terms[j]
        v.append(z);w.append([R.randrange(s) for _ in range(5)])
    coeff=list(map(packed,w))
    post=[]
    for a,start in enumerate(prev):
        h=a//32;l=apply_gates(a,gates)
        value=packed(hi[h])^lo[l]
        for x,y,d in zip(u,v,coeff):
            if (x>>h)&(y>>l)&1:value^=d
        post.append(start^(phys(value) if s==64 else value))
    basis=H-7-5*(s==64)+(26 if L==31 else L-5)
    plan=dict(s=s,L=L,hi=hi,lo=list(map(word,lo)),u=u,v=v,w=w,gates=gates,basis=basis)
    ops=compile_cp(prev,post,plan)
    proof=prove(ops,prev,post)
    assert proof['ccx']==basis+rank
    return dict(A=A,M=32,L=L,s=s,shear=shear,rank=rank,basis=basis,**proof),prev,post,ops
def depth(A):
    H=(A+31)//32
    a,b,c=[table(H,k) for k in (1,2,4)]
    v,t=table(32,1),table(32,2)
    prev=gen_prev(A,32,random.Random(A))
    post=[]
    for j,x in enumerate(prev):
        h=j//32;l=j%32
        r=(h&1)&(l&1)
        s=((h>>1)&1)&((l>>1)&1)
        post.append(x^r^(s<<1)^(((r^s)&((h>>2)&1))<<2))
    p=dict(s=64,L=31,hi=[[0]*5]*H,lo=[[0]*5]*32,u=[a,b],v=[v,t],w=[word(1),word(2)])
    q=prove(compile_cp(prev,post,p,[([0,1],c,word(4))]),prev,post)
    p.update(u=[a,b,a&c,b&c],v=[v,t,v,t],w=[word(1),word(2),word(4),word(4)])
    flat=prove(compile_cp(prev,post,p),prev,post)
    assert flat['ccx']==q['ccx']+1
    return dict(A=A,flat=flat,depth2=q)
def hybrid(A,L,m,planted=True):
    rng=random.Random(A+L*m)
    P=planted_rows(m) if planted else []
    prev=gen_prev(A,16,rng,P)
    pairs=[(1,3),(4,12),(2,8)] if L==6 else [(1,3),(2,7),(4,12),(8,13),(5,9),(6,10)]
    support=[0]+[z for pair in pairs for z in pair]
    coeff=[]
    for h in range((A+15)//16):
        rows=[]
        for i,k in enumerate(support):
            rows.append([rng.randrange(64)&~((1<<(6-(m+4-j)//5))-1) for j in range(5)])
        coeff.append(rows)
    post=[]
    for a,x in enumerate(prev):
        for k,r in zip(support,coeff[a//16]):
            if a&k==k:x^=phys(packed(r))
        post.append(x)
    plan=dict(L=L,m=m,kind='plant16' if planted else 'M16',pairs=pairs,coeff=coeff,keep=[m]*len(pairs))
    ops,meta=compile_product(prev,post,plan)
    rec=prove(ops,prev,post)
    assert not meta['paid_missing'] and rec['ccx']==meta['high']+meta['low']+meta['writes']
    return dict(A=A,L=L,m=m,planted=planted,**meta,**rec)
def mutations(A,prev,post,ops):
    faults={}
    def test(name,changed,before,after,reason):
        try:replay(changed,before,after)
        except (ValueError,AssertionError) as err:
            assert not reason or reason==str(err),(name,str(err))
            faults[name]=faults.get(name,0)+1
        else:raise AssertionError('survived '+name)
    # Address-equality circuit for a tail-only fault, including reversible toggles.
    last=A-1
    toggle=[('X',i) for i in range(11) if not(last>>i&1)]
    comp=[('CCX',0,1,46)]+[('CCX',44+i,i,45+i) for i in range(2,11)]
    for i in range(35):
        bad=ops+toggle+comp+[('CX',55,11+i)]+comp[::-1]+toggle
        test('tail_gate',bad,prev,post,'word')
    for i in range(11):test('selection',ops+[('X',i)],prev,post,'selection')
    for i in range(12):test('scratch',ops+[('CX',i%11,46+i)],prev,post,'scratch')
    count=0
    for i,op in enumerate(ops):
        if op[0]=='CZ' and count<45:
            test('missing_CZ',ops[:i]+ops[i+1:],prev,post,'phase')
            count+=1
    for i in range(12):
        y=post.copy();y[(i*131+3)%A]^=1<<(3*i%35)
        test('target_corruption',ops,prev,y,'word')
    for z in [('CX',1,128),('Z_POW',5),('HMR',49,699050),('CZ',1,7,4567),('CCX',1,1,2)]:
        test('invalid_instruction',ops+[z],prev,post,None)
    assert sum(faults.values())==120
    return dict(A=A,killed=sum(faults.values()),total=120,by_class=faults)
def fixtures():
    out=dict(dual=[],depth=[],hybrid=[],mutations=[])
    for A in (1473,1346,1219):
        for s in (64,128):
            for L in (6,8,10,12,16,31):
                for shear in (False,True) if L==31 else (True,):
                    proof,x,y,ops=synthetic(A,s,L,shear)
                    out['dual'].append(proof)
                    if L==31 and shear and s==64:
                        out['mutations'].append(mutations(A,x,y,ops))
                        if A==1473:Path('example_m32.kmx').write_bytes(kmx(ops).encode())
        out['depth'].append(depth(A))
        for L,m in ((6,22),(12,16)):
            for planted in (True,False):out['hybrid'].append(hybrid(A,L,m,planted))
        print('fixtures',A,peak(),flush=True)
    save('compiler_proofs.json',dict(**out,peak_bytes=peak(),pid=os.getpid()))
def read_npy(path):
    with open(path,'rb') as f:
        assert f.read(8)==b'\x93NUMPY\x01\x00'
        h=ast.literal_eval(f.read(int.from_bytes(f.read(2),'little')).decode('latin1'))
        assert h['descr']=='|u1' and not h['fortran_order']
        a,d=h['shape'];data=f.read()
        assert a==1473 and len(data)==a*d
    return [list(map(packed,(data[i+j:i+j+5] for i in range(0,a*d,d)))) for j in range(0,d,5)]
def prove_row(row):
    name=row.stem
    inp=json.loads(row.read_text())
    path=Path('plans')/(name+'.json.gz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==inp['plan_sha256']
    plans=json.loads(gzip.decompress(path.read_bytes()))
    columns=read_npy(path.with_suffix('').with_suffix('.npy'))
    out=[]
    assert len(plans)==len(columns)-1==inp['n']
    for i,plan in enumerate(plans):
        x,y=columns[i:i+2]
        meta={}
        if plan['kind']=='cp':ops=compile_cp(x,y,plan)
        else:ops,meta=compile_product(x,y,plan)
        rec=prove(ops,x,y,roundtrip=True)
        assert rec['ccx']==inp['ccx'][i]+meta.get('paid_missing',0)
        out.append(dict(**meta,**rec))
    return dict(tag=name,rows=out,peak_bytes=peak(),pid=os.getpid())
def batch():
    Path('proofs').mkdir(exist_ok=True)
    for row in sorted(Path('rows').glob('*.json')):
        f=Path('proofs')/row.name
        if not f.exists():
            out=prove_row(row)
            save(f,out)
            print(row.stem,len(out['rows']),peak(),flush=True)
if __name__=='__main__':
    if 'tests' in sys.argv:fixtures()
    if 'batch' in sys.argv:batch()
