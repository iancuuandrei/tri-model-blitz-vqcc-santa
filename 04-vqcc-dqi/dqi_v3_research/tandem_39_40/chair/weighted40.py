# SPDX-License-Identifier: Apache-2.0
"""Exact output and measurement checks on the archived arithmetic tape, CPU only."""
from pathlib import Path
import numpy as np,sys,json,random,hashlib,time
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'s3'))
from primitives76 import A,M,NS,Builder,scope,wave,places
import joint76,sweep76
def sha(f):
    with f.open('rb') as g:return hashlib.file_digest(g,'sha256').hexdigest()
class Pack(Builder):
    def __init__(self,n,seed):
        super().__init__(n,seed)
        self.old=[]
    def hmr(self,w,mask):
        self.old.extend(self.state[j]for j in w)
        super().hmr(w,mask)
def bits(row):
    return [int.from_bytes(np.packbits((row>>j)&1,bitorder='little').tobytes(),'little')for j in range(12)]
def trial(f,inputs,units,d,seed,target,label,repeat):
    m=len(inputs)-1;N=inputs.shape[1];nu=len(units);assert nu in (1,3)
    it=iter(range(865))
    def words(n):return [[next(it)for _ in range(12)]for _ in range(n)]
    c=words(m+1);heads=[words(2)for _ in units];tails=[words(m)for _ in units];rest=list(it)
    assert rest
    o=Pack(N,seed);z=Pack(N,seed);rand=random.Random(seed^671141)
    for i in range(865):o.state[i]=rand.getrandbits(N)
    for regs,rows in zip([c,*heads],[inputs,*units],strict=True):
        for word,row in zip(regs,rows,strict=True):
            for i,v in zip(word,bits(row)):o.state[i]=v
    inp=o.state.copy()
    f['transform'](o,c,f['chart'](m+1,d))
    z.state[:]=o.state
    flat=f['flat'];src=flat(c[:2]);tar=[flat(w)for w in heads]
    if nu==3 and m>=9:wave.xform3_polarized(o,tails[1:]+tails[:1],heads[1:]+heads[:1],c,d,True,f)
    else:
        for unit,tail in zip(heads,tails):f['xform'](o,tail,unit,c,d,True)
    f['native_place'](o,[c[:2],*heads],d)
    old=[o.state[j] for word in tar for j in word]
    before=[A.emit_prefix(o,src,t)for t in tar]
    if nu==3:
        after=joint76.emit(f,wave,z,tails,heads,c,d)
        f['native_place'](z,[c[:2],*heads],d)
    else:
        ops=sweep76.Sweeps(f);ops.original=A.emit_prefix
        ops.defer(z,tails,heads,c,d,lambda:f['xform'](z,tails[0],heads[0],c,d,True),'individual')
        f['native_place'](z,[c[:2],*heads],d)
        after=[ops.consume(z,src,tar[0],2048)]
        assert not ops.pending
    assert o.state==z.state and o.masks==z.masks and o.old==z.old==old and o.phase==z.phase
    assert len(old)==24*nu
    phase=o.phase.bit_count()
    for b,recs in ((o,before),(z,after)):
        for r in recs:A.free_product_mask(b,r)
        b.check()
        f['native_place'](b,[c[:2],*heads],d)
        f['transform'](b,c,f['chart'](m+1,d),True)
        assert all(b.state[i]==inp[i]for i in [*flat(c),*rest])
        if target is not None:
            for word,row in zip(heads[0],target,strict=True):
                assert [b.state[i]for i in word]==bits(row)
    assert o.ccx_count-z.ccx_count==(15 if nu==1 else 84 if m==7 else 107)
    return dict(block=label,quadratic=d,m=m,occurrences=repeat,Told=o.ccx_count,Tnew=z.ccx_count,matched_sign_coordinates=N*len(old),omitted_sign_flips=phase,peak=z.peak)
def main():
    report=json.loads((root/'results/inputs40.json').read_bytes())
    p=root/'tmp/operands40.bin'
    assert sha(p)==report['operands_sha'] and report['exceptional']==0
    table=np.memmap(p,mode='r',dtype='<u2',shape=(report['stride'],report['rows']))
    f=scope(NS(A=A));k=0;rows=[]
    def take(n):
        nonlocal k
        k+=n;return table[k-n:k]
    def run(c,tt,target,label,r):rows.append(trial(f,c,tt,d,40400+len(rows),target,label,r))
    for i,d in enumerate(report['places']):
        assert d==places[i].d
        n=17-2*i;m=n-2
        B,C,R,Q,H,J,ar,br=map(take,[n,n-1,2,2,2,2,2,2])
        run(B,[R],ar,'R',2)
        if m>1:run(C,[Q],br,'Q',1+(m<7))
        if m>=7:run(C,[Q,H,J],br,'Q+H0+H1',1)
        else:
            run(C,[H],None,'H0',1);run(C,[J],None,'H1',1)
        print(i,d,m,len(rows),flush=True)
    assert k==report['stride']
    def sumw(key):return sum(r[key]*r['occurrences']for r in rows)
    out=dict(VERIFIED_isolated=dict(test_rows=report['rows'],cases=len(rows),errors=0,all_mask_coeffs=sum(r['matched_sign_coordinates']for r in rows),
           tested_negative_flips=sum(r['omitted_sign_flips']for r in rows),old=sumw('Told'),new=sumw('Tnew'),saving=sumw('Told')-sumw('Tnew'),peak=max(v['peak']for v in rows),
           inputs=report,layout=rows,code={p:sha(root/'s3'/p)for p in ('sweep76.py','joint76.py','primitives76.py')}),
           scope='Operand and unit words from #76 arithmetic recurrence. Independent dirty tails and spectators. Compare all measured inputs, old vs new, including the old record coefficient of each HMR. Unchanged outer payment not reimplemented in this test.')
    assert out['VERIFIED_isolated']['saving']==977
    (root/'results/weighted40.json').write_text(json.dumps(out,indent=2)+'\n')
    print({k:v for k,v in out['VERIFIED_isolated'].items()if isinstance(v,int)})
if __name__=='__main__':main()
