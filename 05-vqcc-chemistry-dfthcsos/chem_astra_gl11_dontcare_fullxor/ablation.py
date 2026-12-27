# SPDX-License-Identifier: Apache-2.0
"""A paired, fully emitted 1+6+4 split, with one switch changing the observed domain.
Uses exactly the same upper and lower matrix factorizer in both arms."""
from linear import *
from support38 import fmt
from emit import emit,prove
import kmb
from archive import dump,sha

def mobius(x,n):
    for i in range(n):
        lowmask=((1<<(1<<i))-1)*(((1<<(1<<n))-1)//((1<<(2<<i))-1))
        x^=(x&lowmask)<<(1<<i)
    return x

def construct(delta,k,zero,base,shear=0):
    out=base/('fixed' if zero else 'masked')
    out.mkdir(exist_ok=True,parents=True)
    ops=['plan 1','sel 11','words 5 7','scratch 69'];bank=[]
    cnot=[f'c {i} > 10' for i in bits(shear)]
    ops.extend(cnot)
    def cache(start,n):
        ids={0:128,**{1<<j:start+j for j in range(n)}}
        for m in sorted(range(1,1<<n),key=int.bit_count):
            if m in ids:continue
            i=46+len(bank);bank.append(i);ids[m]=i
            ops.append(fmt(1<<ids[m&-m],1<<ids[m&(m-1)],i))
        return ids
    l=cache(0,4);h=cache(4,6)
    assert bank==list(range(46,114))
    def form(x,n,ids):return sum(1<<ids[i] for i in bits(mobius(x,n)))
    def linear(m,dst):
        if m:ops.append(f'l {dst} '+('~ ' if m>>128 else '')+'= '+' '.join(str(i) for i in bits(m&((1<<128)-1))))
    def do(T,partial,dst):
        # The row and column through (0,0) are affine in the two resident banks.
        g=sum(((x^T[0])&1)<<j for j,x in enumerate(T)); f=T[0]
        M=[t^f^(((g>>i)&1)*65535)for i,t in enumerate(T)]
        if partial:
            # There are twelve complete rows, then three observed cells.
            # Lift the last two non-reference coordinates into the span if possible.
            m=solve(span([x&6 for x in M[:12]]),M[12]&6)
            M[12]=mul(m,M[:12]) if m is not None else M[12]&6
            M[13:]=[0]*51
            g&=8191
        Y=[];B={}
        for y in M:
            if add(B,y,1<<len(Y))==None:Y.append(y)
        masks=[solve(B,y) for y in M]
        G=[sum(((m>>i)&1)<<j for j,m in enumerate(masks)) for i in range(len(Y))]
        if dst==114:
            # Save the original, pre-pairing expansion for a checkable phase repair.
            fix=[('~' if i==128 else str(i)) for i in bits(form(f,4,l)^form(g,6,h))]
            for i in range(1,16):
                hv=sum(((mobius(x,4)>>i)&1)<<j for j,x in enumerate(M))
                fix.extend(f'{l[i]}.{h[j]}'for j in bits(mobius(hv,6)))
        for j in range(0,len(Y),2):
            y,a=Y[j],G[j]
            z,b=(Y[j+1],G[j+1]) if j+1<len(Y) else (0,0)
            ops.append(fmt(form(y,4,l)^form(b,6,h),form(z,4,l)^form(a,6,h),dst))
            f^=y&z;g^=a&b
        linear(form(f,4,l)^form(g,6,h),dst)
        return len(Y),fix if dst==114 else []
    # Free output fan selection is identical between arms. Compute each
    # independent bit once, even when it feeds two destination wires.
    required=np.pad(delta,((0,2048-A),(0,0)))
    cols=wordcols(required)
    basis=[];fan=[];B={}
    for i,x in enumerate(cols):
        m=add(B,x,1<<len(basis))
        if m is None:basis.append(x);fan.append(1<<i)
        else:
            for j in bits(m^(1<<len(basis))):fan[j]^=1<<i
    ranks=[]
    for col,d in zip(basis,fan):
        lo=[(col>>(16*j))&65535 for j in range(64)]
        diff=[v^((col>>(1024+j*16))&65535) for j,v in enumerate(lo)]
        if shear:
            assert not zero and 0<shear<1024
            # Reconstruct the same minimal extension of the derivative
            # as do() uses. Relabel the base slice before factoring it.
            f=diff[0];g=[(t^f)&1 for t in diff]
            M=[v^f^(g[i]*65535)for i,v in enumerate(diff)]
            m=solve(span([x&6 for x in M[:12]]),M[12]&6)
            M[12]=mul(m,M[:12]) if m is not None else M[12]&6
            E=[M[i]^f^g[i]*65535 if i<13 else f for i in range(64)]
            for i in range(64):
                minus=sum((((16*i+j)&shear).bit_count()%2)<<j for j in range(16))
                lo[i]^=E[i]&minus
        # Expand lower-slice fan using the spare clean fan qubit on products.
        j=next(bits(d));start=len(ops)
        n,_=do(lo,False,11+j)
        lower=ops[start:];ops[start:]=[]
        for op in lower:
            if d.bit_count()==1:ops.append(op)
            elif op.startswith('s '):ops.append(op+' > '+' '.join(str(i+11) for i in bits(d^(1<<j))))
            else:
                for i in bits(d):ops.append(f'l {11+i} '+op.split(' ',2)[2])
        r,fix=do(diff,not zero,114)
        ops.append(fmt(1<<10,1<<114,11+j,(d^(1<<j))<<11))
        ops.append('m 114 = '+' '.join(fix))
        ranks.append([n,r])
    ops.extend(f'e {i}' for i in reversed(bank))
    ops.extend(reversed(cnot))
    p=out/f'{k}.plan';p.write_text('\n'.join(ops)+'\n')
    f=out/f'angle_k_{k}.kmb';f.write_bytes(emit(p))
    c=kmb.Circuit.from_file(f)
    row=prove(c,required if zero else delta)
    assert row['ccx']==68+len(ranks)+sum((r+1)//2 for t in ranks for r in t)
    row.update(k=k,ranks=ranks,sha256=sha(f))
    return row

def run(path,folder):
    w=np.load(path)['angle_words'];base=Path(folder)
    data={'fixed':[],'masked':[]}
    for k in range(15):
        d=w[:,5*k:5*k+5]^(w[:,5*k-5:5*k] if k else 0)
        for tag in data:data[tag].append(construct(d,k,tag=='fixed',base))
        print(k,*[data[tag][-1]['ccx'] for tag in data],flush=True)
    t={a:sum(k['ccx'] for k in rows) for a,rows in data.items()}
    print(t,flush=True)
    dump(base/'ablation.json',dict(totals=t,controlled_saving=t['fixed']-t['masked'],arms=data))
if __name__=='__main__':run(*sys.argv[1:])
