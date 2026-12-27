# SPDX-License-Identifier: Apache-2.0
"""Check old pivot events independently of coefficient hoisting and interpolation.
Call from the source directory with tmp/tapes.bin and ../receipts/snap.txt present.
"""
import json,sys,struct
from pathlib import Path
src=Path(__file__).resolve().parent
proof=src.parent/'receipts'
sys.path.insert(0,str(next((src/'stack/fixed_input/runs').glob('*block-source'))))
from quadratic import deflate,Place,places
from source_maps import M,v
OLD=(0,1,2,3,4,5,7,8,9,10,11,14,15,12,13,16,6)
Z=(0,0)
pack=lambda t:t[0]|(t[1]<<12)
def recurrence(S,seq):
    M.t_of=lambda i:2*seq[i]
    _,Y,_,_=v.data8(S)
    n=Y[0][0]
    h=[M.head_coeffs(M.kinv(n),0)]
    log=[]
    c=(1,0)
    for a in range(1,17):
        ka=M.kappa(a)
        y,dy=Y[a]
        k0=ka^M.kappa(0)
        e=M.kmul(c,M.kadd(M.kscale(v.C.ksqrt(dy),M.sqrt(k0)),v.C.ksqrt(y)))
        n,d=M.kmul(c,y),c
        for j,(u,w) in enumerate(h):
            k=(j+1)//2
            q=ka^M.kappa(k)
            coef=(M.sqrt(w),0)
            if j%2==0:
                coef=M.kadd((M.sqrt(u),0),M.kscale(v.C.ksqrt((2*seq[a]^q,1)),M.sqrt(w)))
            e=M.kadd(e,M.kmul(coef,n))
            if j%2==0:e=M.kscale(e,M.inv(q))
            n,d=M.kscale(M.kadd(d,M.kmul(M.head_at((u,w),a),n)),M.inv(q)),n
        flip=n==Z and a>=9
        if flip:n,d=d,n
        step=dict(node=a,field_index=seq[a],pre_swap_zero=flip,den=pack(n),numerator=pack(d),jet=pack(e))
        log.append(step)
        if n==Z:break
        i=M.kinv(n)
        pa=M.head_coeffs(M.kmul(d,i),a)
        x=M.kadd(M.kmul(e,i),(M.sqrt(pa[1]),0))
        pb=M.head_coeffs(v.C.ksq(M.kinv(x)) if x!=Z else Z,a)
        step.update(first=pack(pa),second=pack(pb))
        h.extend([pa,pb])
        c=(1,0) if a<=2 else i
    return log
def converter(d):
    m0=Place(2048)
    a=[M.sqrt(v)for v in d[1::2]];b=[M.sqrt(v) for v in d[::2]]
    if not a[-1]:return dict(degenerate=True)
    top=M.div(b[-1],a[-1]);b=M.trim([x^M.mul(top,y)for x,y in zip(b,a)])
    out=dict(roots=sum(M.peval(d,x)==0 for x in range(1,4096)),factors=[],frames=[])
    for j in range(17):
        p=[M.kappa(j),1,1]
        z=d[:]
        mult=0
        while z:
            qq,rr=M.pdivmod(z,p)
            if M.trim(rr):break
            mult+=1
            z=M.trim(qq)
        if mult:out['factors'].append(dict(node=j,constant=p[0],multiplicity=mult))
    for i,m in enumerate(places[:8]):
        row,why=deflate(a,b,m)
        frame=dict(level=i,first=pack(m.reduce(b)),status=why or 'OK')
        out['frames'].append(frame)
        if why:
            div,rem=M.pdivmod(a,b)
            frame.update(a=a,b=b,quotient=div,remainder=M.trim(rem))
            break
        rr,q,a,b=row
        lo,hi=m.reduce(a)
        shift=next(x for x in range(4096) if M.mul(x,x)^x==m.d^2048)
        frame['second']=pack((lo^M.mul(shift,hi),hi))
    return out
def weight(S):
    # For distinct nonzero positions the Hankel matrix factors as
    # V diag(e_j * x_j) V^T, hence has rank equal to the weight <= 35.
    piv={}
    for i in range(35):
        r=S[i+1:i+36]
        while any(r):
            j=next(j for j,t in enumerate(r)if t)
            if j not in piv:
                inv=M.inv(r[j])
                piv[j]=[M.mul(inv,x)for x in r]
                break
            r=[x^M.mul(r[j],y)for x,y in zip(r,piv[j])]
    return len(piv)

def main():
    raw=(src/'tmp/tapes.bin').read_bytes()
    lines=[r.split()for r in (proof/'snap.txt').read_text().splitlines()]
    cases=json.loads((proof/'replay-164f700eac81b46d.json').read_text())['cases']
    seqnew=json.loads((src/'stack/placement.json').read_text())['order']
    results=[]
    for j,case in enumerate(cases):
        shift=1+sum((int(r)>>j&1)<<int(i)for k,i,r in lines[:12])
        s=struct.unpack_from('<70H',raw,j*8364+34)
        S=[0]+[M.mul(v,M.EXP[((i+1)*shift)%4095])for i,v in enumerate(s)]
        path=recurrence(S,OLD)
        obs=[tuple(int(z.split(',')[j],16)for z in row[3:])for row in lines if row[2]=='in_forward']
        for k,r in enumerate(path[:15]):
            want=(r['den'],r['numerator'],r['jet'])
            assert want==obs[k],(j,k+1,want,obs[k])
        a,b=[tuple(int(z.split(',')[j],16)for z in r[3:])for r in lines if r[2]=='key']
        d=[(a[0]>>(12*i))&4095 for i in range(36)]
        conv=converter(d)
        other=recurrence(S,seqnew)
        tags=[r for r in lines if r[2]=='in_multi_div']
        for k,t in enumerate(conv.get('frames',())):
            if 'second' in t:assert t['second']==int(tags[k][3].split(',')[j],16)
        wrong=next(int(r[2])for r in lines if r[0]=='out' and int(r[1])==j)
        assert wrong==len(case['wrong_bits'])
        event=[(z['node'],z['den'],z['jet']) for z in path if z['pre_swap_zero'] or z['den']==0 or z.get('second')==0]
        print(j,weight(S),shift,wrong,len(obs[:len(path)]),event,conv.get('factors'),conv.get('frames',[0])[-1],flush=True)
        results.append(dict(weight=weight(S),origin=case['origin'],salt=case['salt'],batch=case['batch'],lane=case['lane'],shift=shift,
            changed_bits=wrong,first15_checked=len(path[:15]),direct_recurrence=path,converter=conv,
            key_distance=[(x^y).bit_count()for x,y in zip(a,b)],reordered_recurrence=other))
    (proof/'diagnosis.json').write_text(json.dumps(dict(old=OLD,new=seqnew,records=results),indent=2))
if __name__=='__main__':main()


