"""Zero-ancilla Kickmix accumulation, self-checking exact symbolic replay."""
from pathlib import Path
import json
import hashlib
from functools import lru_cache
import numpy as np
import kickmix as km
import fields as f
from fields import bits, mul, power, xs, coords, apply, sub
import audit
from extras import dot_lift, verify_dot

OUT=Path('primitives')


def dual(form,cols):
    return sum(((form&x).bit_count()&1)<<i for i,x in enumerate(cols))


def scalar_cols(a,k=12):
    return [mul(a,1<<i) for i in range(k)]


def trace(x):
    return xs(power(x,1<<i) for i in range(12))


TRACE=sum(trace(1<<i)<<i for i in range(12))
DELTA=TRACE&-TRACE


def project(a):
    return a ^ (DELTA if (TRACE&a).bit_count()&1 else 0)


def trace_projected(g):
    # Align one factor on each side with the absolute trace, at distinct terms.
    # Restrict both operands by P(a)=a+delta*Tr(a).  Off the trace-zero
    # subspace this computes the projected product, never a generic multiplier.
    def align(form):
        columns=[dual(form,scalar_cols(1<<i)) for i in range(12)]
        return coords(columns)(TRACE)
    alpha,beta=align(g[0][0]),align(g[1][1])
    u=[mul(alpha,project(1<<i)) for i in range(12)]
    v=[mul(beta,project(1<<i)) for i in range(12)]
    post=power(mul(alpha,beta),4094)
    h=[(dual(a,u),dual(b,v),mul(w,post)) for a,b,w in g]
    return [(a,b,w) for a,b,w in h if a and b and w]


def trace64():
    # In K=F64[theta], theta^64=theta+1. Relative trace is the high component.
    # xy + (xy)^64 = (x0+x1)(y0+y1) + x0*y0.
    F=sub(2)
    B=[1,F[2]]
    gen=sub(6)[2]
    base=f.eval_cols(f.poly(gen,3),B)
    theta=next(x for x in range(2,4096) if power(x,64)^x==1)
    decode=coords(base+[mul(theta,x) for x in base])
    points=[None]+F
    inv=coords([sum(x<<(2*j) for j,x in enumerate(col)) for col in zip(*[
        [F.index(u) for u in f.eval_cols(f.poly(p,5),B)] for p in points])])
    out=f.eval_cols(f.poly(gen,5),B)
    terms=[]
    for i,p in enumerate(points):
        evals=[F.index(u) for u in f.eval_cols(f.poly(p,3),B)]
        w=apply(out,inv(1<<(2*i)))
        for both in [True,False]:
            def evaluate(t):
                z=decode(t)
                z=(z&63)^((z>>6) if both else 0)
                return xs(evals[j] for j in bits(z))
            forms=[sum(((evaluate(1<<j)>>k)&1)<<j for j in range(12)) for k in range(2)]
            for k in range(2):
                terms.append((forms[k],forms[k],mul(w,mul(B[k],xs(B)))))
            t=xs(forms)
            terms.append((t,t,mul(w,mul(B[0],B[1]))))
    return terms


def doubled(g):
    return g+[(u<<12,v<<12,w) for u,v,w in g]


def compile_gates(terms,width,k,square=False):
    # Track linear forms on the two inputs and columns of the logical output
    # basis. A row-add on output coordinates uses a physically transposed CX.
    basis=[[1<<i for i in range(n)] for n in (width,width,k)]
    offsets=(0,width,2*width)
    gates=[]
    def add(d,i,j):
        assert i!=j
        basis[d][i]^=basis[d][j]
        a,b=(i,j) if d==2 else (j,i)
        gates.append(('CX',offsets[d]+a,offsets[d]+b))
    remain=terms[:]
    while remain:
        transforms=[coords(col) for col in basis]
        def indexed(t):
            return [tr(v) for tr,v in zip(transforms,t)]
        candidates=[indexed(t) for t in remain]
        pick=min(range(len(remain)),key=lambda i:sum(x.bit_count() for x in candidates[i]))
        t=remain.pop(pick)
        indices=[]
        for d,mask in enumerate(candidates[pick]):
            options=list(bits(mask))
            pivot=max(options,key=lambda j:(basis[d][j].bit_count(),-j))
            for j in options:
                if pivot!=j:
                    add(d,pivot,j)
            assert basis[d][pivot]==t[d]
            indices.append(offsets[d]+pivot)
        gates.append(('CCX',*indices))
    for d,rows in enumerate(basis):
        for j in range(len(rows)):
            if not (rows[j]>>j)&1:
                add(d,j,next(i for i in range(j+1,len(rows)) if rows[i]>>j&1))
            for i in range(len(rows)):
                if i!=j and rows[i]>>j&1:
                    add(d,i,j)
        assert rows==[1<<i for i in range(len(rows))]
    if square:
        for i in range(12):
            for j in bits(mul(1<<i,1<<i)):
                gates.append(('CX',i,36+j))
    return gates


@lru_cache(None)
def expected(kind,i,j):
    if kind=='mul24':
        return mul(1<<i,1<<j)
    if i//12!=j//12:
        return 0
    x,y=1<<(i%12),1<<(j%12)
    if kind in ('projected','dot_projected'):
        x,y=project(x),project(y)
    z=mul(x,y)
    return z^power(z,64) if kind=='trace64' else z


def symbolic(path,kind,width,k,nq):
    # Exact Boolean polynomial replay of the serialized gate stream. The
    # allowed CCX controls always come from disjoint input blocks.
    wires=[1<<i for i in range(nq)]
    count=0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        op,*fields=line.split()
        ids=[int(u.removeprefix('q')) for u in fields]
        assert all(0<=i<nq for i in ids) and len(ids)==len(set(ids))
        if op=='CX':
            a,b=ids
            wires[b]^=wires[a]
        elif op=='CCX':
            a,b,c=ids
            assert a<width<=b<2*width<=c<2*width+k
            left=wires[a]
            right=wires[b]>>width
            assert 0<left<1<<width and 0<right<1<<width and right<<width==wires[b]
            wires[c]^=xs(right<<(nq+i*width) for i in bits(left))
            count+=1
        else:
            raise ValueError(op)
    want=[1<<i for i in range(nq)]
    for i in range(width):
        for j in range(width):
            for bit in bits(expected(kind,i,j)):
                want[2*width+bit]^=1<<(nq+i*width+j)
    if kind=='square':
        for i in range(12):
            for j in bits(mul(1<<i,1<<i)):
                want[36+j]^=1<<i
    if want!=wires:
        raise ValueError(('symbolic gate replay mismatch',str(path),[i for i in range(nq) if want[i]!=wires[i]]))
    return count


def circuit(name,kind,g):
    width=24 if kind in ('dot','dot_projected','mul24') else 12
    k=24 if kind=='mul24' else 12
    nq=2*width+k+(12 if kind=='square' else 0)
    assert all(0<x<1<<width and 0<y<1<<width and 0<w<1<<k for x,y,w in g)
    for i in range(width):
        for j in range(width):
            v=xs(w for a,d,w in g if (a>>i)&1 and (d>>j)&1)
            assert v==expected(kind,i,j),(kind,i,j,v,expected(kind,i,j))
    gates=compile_gates(g,width,k,kind=='square')
    inp='\n'.join(op+' '+' '.join('q'+str(i) for i in qs) for op,*qs in gates)
    c=km.Circuit(inp)
    # A subfield-valued result can leave high accumulator bits untouched.
    assert 0<c.num_qubits<=nq and c.num_bits==0
    hashes={}
    for ext in ['kmx','kmb']:
        path=OUT/(name+'.'+ext)
        c.to_file(path,format=ext)
        assert km.Circuit.from_file(path,format=ext)==c
        hashes[ext]=hashlib.sha256(path.read_bytes()).hexdigest()
    count=symbolic(OUT/(name+'.kmx'),kind,width,k,nq)
    assert count==len(g)==c.operation_statistics().num_toffoli_like
    return {'operation':kind,'ccx':count,'cx':len(gates)-count,'qubits':nq,'kickmix_width':int(c.num_qubits),'ancillas':0,
            'exact_tensor':True,'exact_serialized_anf':True,'roundtrip':True,'sha256':hashes}


def cases():
    g=f.canonical('results/a2_sample_a2_crt00.txt')
    yield 'mul12','mul12',g
    yield 'mul12_gf4','mul12',f.canonical('results/a1_sample_a1_crt01.txt')
    yield 'mul24','mul24',f.canonical('seeds/a4_g2_00.txt')
    yield 'mul24_gf8','mul24',f.canonical('seeds/a3_g2_00.txt')
    yield 'mul12_and_square','square',g
    yield 'mul12_reltrace64','trace64',trace64()
    h=trace_projected(g)
    yield 'mul12_trace0','projected',h
    yield 'dot12_trace0','dot_projected',doubled(h)
    yield 'dot12','dot',audit.verified(Path('results/dot2_sample_dot2_crt00.txt'))[-1]
    # Process every future strict improvement after independent verification.
    for path in sorted(Path('results').glob('*.r*.txt')):
        kind,b,n,r,rows=audit.verified(path)
        if kind!='leaf':
            yield path.stem,kind,rows


def run():
    OUT.mkdir(exist_ok=True)
    manifest={}
    for name,kind,g in cases():
        manifest[name]=circuit(name,kind,g)
        print(name,len(g),'CCX',manifest[name]['cx'],'CX',flush=True)
    (OUT/'manifest.json').write_text(json.dumps({'gf12_modulus':'0x1053','gf24_relation':'Y^2 + Y + 2048',
        'absolute_trace_mask':hex(TRACE),'projection_delta':hex(DELTA),'circuits':manifest},indent=2))


if __name__=='__main__':
    run()
