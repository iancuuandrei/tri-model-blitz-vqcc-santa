# SPDX-License-Identifier: Apache-2.0
"""A complete D,N to scan-ready K conversion in the original 71 field words."""
from pathlib import Path
fusion=Path(__file__).resolve().with_name('emit_fusion.py')
exec(compile(fusion.read_text().split('\nwalk=fwalk;truth=fused_truth')[0],str(fusion),'exec'))
from compact_finish import basis,interp
from finish_fusion import square
from source_panel import scale


@lru_cache(None)
def hroot(i):
    m=places[i];x=(0,1)
    for _ in range(23):x=kmul(m,x,x)
    assert kmul(m,x,x)==(0,1)
    return tuple(transpose([kmul(m,x,[1,0]),kmul(m,x,[0,1])]))


def add_pair(b,src,dst,mat):
    for k,row in enumerate(mat):
        for j,x in enumerate(row):axpy(b,src[j],dst[k],x)


@lru_cache(None)
def trace_row(i,size):
    s0=pad(basis(0,size,i,0),2*size)[-1];s1=pad(basis(0,size,i,1),2*size)[-1];d=places[i].d
    return ((s0,s1),(s1,s1^M.mul(d,s0)))


@lru_cache(None)
def scan_chart(n,size):
    cols=[]
    P=list(factors(0,size))
    for j in range(n):
        t=[0]*j+[1];q,r=M.pdivmod(t,P)
        cols.append([x for m in places[:size] for x in m.reduce(t)]+pad(q,n-2*size))
    return tuple(transpose(cols))


def top_trace(b,B,w,H,i,size):
    T=trace_row(i,size);transform(b,B,T)
    for inp,coef in zip(w,B):xor_product(b,inp,coef,H)
    transform(b,B,T,True)


def final_cells(b,A,Be,U,W,H,reverse,recs=None):
    size=(len(U)-1)//2;created={}
    for i in (reversed(range(size)) if reverse else range(size)):
        m=places[i];J=chart(len(A),m.d);transform(b,A,J);transform(b,Be,J)
        a,be=A[:2],Be[:2];u=U[2*i:2*i+2];v=W[2*i:2*i+2];theta=hroot(i)
        if not reverse:top_trace(b,a,v,H,i,size)
        add_pair(b,a,be,theta);add_pair(b,v,u,theta)
        native_place(b,[a,be,u,v],m.d);aw=flat(a);sw=flat(be);uw=flat(u);vw=flat(v)
        if reverse:
            du=multi_div(b,sw,[uw]);pay_division(b,sw,[uw],du);O.A.repay_product_input(b,uw,recs[i][1])
            O.A.product(b,aw,uw,vw,2048)
            dv=multi_div(b,sw,[vw]);pay_division(b,sw,[vw],dv);O.A.repay_product_input(b,vw,recs[i][0])
        else:
            recV=O.A.emit_prefix(b,sw,vw,2048);O.A.product(b,aw,uw,vw,2048)
            recU=O.A.emit_prefix(b,sw,uw,2048);created[i]=(recV,recU)
        native_place(b,[a,be,u,v],m.d);add_pair(b,v,u,theta);add_pair(b,a,be,theta)
        if reverse:top_trace(b,a,v,H,i,size)
        transform(b,Be,J,True);transform(b,A,J,True)
    return created


# Hybrid revision: simultaneous 17-coefficient border multiplications.
from coupled import pair as _border

def finish_map(b,D,N,reverse=False,record=None):
    n=(len(N)-1)//2;size=(n-1)//2;A=D[1::2];Be=D[::2];U=N[::2][:-1];W=N[1::2];H=N[-1];q=Be[-1];s=A[-1];src=Be[:-1]
    V.NewOuter._basis(b,D+N,2048)
    if reverse:
        transform(b,U+[H],scan_chart(n+1,size));transform(b,W,scan_chart(n,size))
        b.swap(H,W[-1]);b.swap(U[-1],H)
        final_cells(b,A,Be,U,W,H,True,record['final'])
        new=scalar_div(b,s,[q])[0];b.cz(q,record['q']);b.free(record['q']);phase_product(b,s,q,new,kernel(12));b.free(new)
        xor_product(b,q,W[-1],U[-1]);xor_product(b,q,U[-1],H)
        for coef,dst in zip(A,src):xor_product(b,coef,q,dst)
        fwalk(b,A,src,[U,W],n,True,record['core'])
        _border(b,A,H,q,U,src)
        scalar_div(b,s,[H,q],True,record['border']);V.NewOuter._basis(b,D+N,2)
        return None
    border=scalar_div(b,s,[H,q])
    _border(b,A,H,q,U,src)
    core=fwalk(b,A,src,[U,W],n,False,None)
    for coef,dst in zip(A,src):xor_product(b,coef,q,dst)
    xor_product(b,q,U[-1],H);xor_product(b,q,W[-1],U[-1])
    qrec=mul_keep(b,s,q);cells=final_cells(b,A,Be,U,W,H,False)
    b.swap(U[-1],H);b.swap(H,W[-1])
    transform(b,U+[H],scan_chart(n+1,size),True);transform(b,W,scan_chart(n,size),True)
    V.NewOuter._basis(b,D+N,2);return dict(border=border,core=core,q=qrec,final=cells)


def real_reference(d,y,n):
    a=[M.sqrt(x) for x in d[1::2]];Aev=[M.sqrt(x) for x in d[::2]]
    if not a[-1]:raise ZeroDivisionError
    qt=M.div(Aev[-1],a[-1]);bb=add(Aev,scale(a,qt));rr=[[M.sqrt(x) for x in y[::2][:-1]],[M.sqrt(x) for x in y[1::2]]];H=M.div(M.sqrt(y[-1]),a[-1]);rr[0]=pad(add(rr[0],scale(a[:-1],H)),n)
    if any(places[i].reduce(d)==(0,0) for i in range((n-1)//2)):raise ZeroDivisionError
    frames=[];nn=n;aa=a
    for i in range((n-1)//2):
        m=places[i];df,why=deflate(aa,bb,m)
        if why:raise ZeroDivisionError
        r,q,c,e=df;h=[m.quotient(m.reduce(x),m.reduce(c)) for x in rr];rr=[pad(divexact(add(x,mul(c,v)),m.poly),nn-2) for x,v in zip(rr,h)];frames.append((aa,bb,r,q,c,e,m,h));aa,bb=c,e;nn-=2
    if not bb or not bb[0]:raise ZeroDivisionError
    K=packed(frames,[M.div(x[0],bb[0]) for x in rr],H,qt);P=square(factors(0,(n-1)//2));assert not M.trim(M.pmod(add(mul(square(a),K),mul(P,y)),d));return pad(K,2*n+1)


start=time.monotonic();n=args.degree;sh=args.shots
print(json.dumps(dict(pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),degree=n)),flush=True)
b=km.CircuitBuilder();b.set_max_qubits(889);D=[b.create_quantum_register(12,'D'+str(i)) for i in range(2*n+2)];N=[b.create_quantum_register(12,'N'+str(i)) for i in range(2*n+1)];sp=b.create_quantum_register(865-12*(4*n+3),'occupied');masks=[b.create_classical_register(12,'mask'+str(i)) for i in range(len(N))]
rec=finish_map(b,D,N)
for i,(w,m) in enumerate(zip(N,masks)):
    if i or not args.skip_return_mask:b.cz(w,m)
if not args.forward:finish_map(b,D,N,True,rec)
circ=b.finish_circuit();stats=circ.operation_statistics();print(json.dumps(dict(T=stats.num_toffoli_like,Q=circ.num_qubits,operations=len(circ))),flush=True)
rng=np.random.default_rng(args.seed);input_vals=np.zeros((4*n+3,sh),dtype=np.uint64);expected=np.zeros((len(N),sh),dtype=np.uint64);ms=rng.integers(4096,size=(len(N),sh),dtype=np.uint64);ph=np.zeros(sh,dtype=bool);rej=0
for i in range(sh):
    while True:
        d=list(map(int,rng.integers(4096,size=len(D))));y=list(map(int,rng.integers(4096,size=len(N))))
        try:z=real_reference(d,y,n);break
        except ZeroDivisionError:rej+=1
    input_vals[:,i]=d+y;expected[:,i]=z;t=0
    for a,m in zip(z,ms[:,i]):t^=a&int(m)
    ph[i]=bool(t.bit_count()&1)
sim=km.Simulator(batch_size=sh,seed=args.seed,counting_operations=True);sim.use_same_registers_as(circ);sv=rng.integers(0,2,(len(sp),sh),dtype=np.uint8).astype(bool);sim.write_across_shots(sp,sv)
for r,v in zip(D+N+masks,[*input_vals,*ms]):sim.write_across_shots(r,bits(v))
sim.do(circ);ve=np.any(sim.read_across_shots(sp)^sv,axis=0)
for r,v in zip(D+N, [*input_vals[:len(D)],*(expected if args.forward else input_vals[len(D):])]):ve|=np.any(sim.read_across_shots(r)^bits(v),axis=0)
anc=km.array([km.q(i) for i in range(865,circ.num_qubits)]);ve|=np.any(sim.read_across_shots(anc),axis=0);pe=None if args.forward else int((sim.read_phase_flipped_across_shots()^ph).sum());assert not ve.any() and (args.forward or bool(pe)==args.skip_return_mask),(ve.sum(),pe)
out=dict(degree=n,shots=sh,seed=args.seed,Q=circ.num_qubits,T=stats.num_toffoli_like,forward=args.forward,negative=args.skip_return_mask,value_scratch_errors=int(ve.sum()),phase_errors=pe,seconds=time.monotonic()-start,irreducible_rejects=rej,claim='Full actual 36 locator plus 35 raw numerator physical map, through public root-free scan numerator, all dirty inputs and full return. External extractor and scan not included.')
(args.out/'complete_finish.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
