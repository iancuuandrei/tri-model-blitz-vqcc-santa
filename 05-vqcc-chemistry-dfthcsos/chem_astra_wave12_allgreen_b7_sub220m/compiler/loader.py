# SPDX-License-Identifier: Apache-2.0
"""Build full XOR from regenerated numerical output. Never consumes external plans."""
from wave import *
from rank import cols,reduce_basis
from dictionary import data
import prove,hashlib
def fold(q,E,equal=True):
    # Adapt #37 signfold. Fix the daughter signs and propagate up to the root.
    s=np.zeros((len(q),76),np.int64);out=q.copy()
    for k in reversed(range(75)):
        p,c=E[k];a=s[:,p];v=s[:,c]
        h=(q[:,k]*(1-2*(a^v)))%128
        flip=(h>>6)^(((h>>5)&1) if equal else 0)
        out[:,k]=h^(flip<<6)
        s[:,p]=a^flip
    assert (out>>6==(((out>>5)&1) if equal else 0)).all()
    return out,1-2*s[:,0]
def decode(q,E):
    v=np.zeros((len(q),76));v[:,0]=1.
    for j,(p,c) in enumerate(E):
        ang=q[:,j]*(np.pi/64)
        v[:,c]=v[:,p]*np.sin(ang);v[:,p]*=np.cos(ang)
    return v
def deadmask(w,tree):
    live=np.zeros((len(w),76),bool);live[:,0]=1
    out=np.zeros_like(w,bool)
    for i,(a,b) in enumerate(tree):
        out[:,i]=~live[:,a]
        live[:,b]=live[:,a] & (w[:,i]%64!=0)
        live[:,a]&=w[:,i]%64!=32
    return out
def gauge(src,J,mode='fold'):
    z=dict(np.load(src+'.npz',allow_pickle=False))
    extra={}
    if mode=='sorted':
        from relabel import reindex
        extra=reindex(z)
    q=z['angle_words'];E=z['tree_edges'];assert z['brot']==7
    dead=deadmask(q,E);orig=q.copy()
    q,sign=fold(q,E,mode in ('fold','sorted'))
    before=q.copy()
    for k in range(75):
        q[dead[:,k],k]=q[dead[:,k],k-J] if k>=J else 0
    if extra:q=(q&~1)|(before&1)
    assert np.array_equal(deadmask(q,E),dead)
    u=decode(q,E);dev=float(abs(u-sign[:,None]*decode(orig,E)).max())
    assert dev<1.e-13 and np.all(q%2==orig%2,where=~dead)
    assert np.max(abs(decode(orig,E)[76:]-z['U'].reshape(-1,76)))<1.e-13
    z.update(U=u[76:].reshape(z['U'].shape),angle_words=q)
    info=dict(relabel=extra,mode=mode,sign_changes=int((sign<0).sum()),gauge_edits=int((before!=orig).sum()),dead=int(dead.sum()),dead_edits=int((before!=q).sum()),max_signed_deviation=dev)
    def ranks(q):
        return {str(l):[len(data(d,7,l)[1]) for d in deltas(q,J)] for l in (3,4)}
    info.update(initial_ranks=ranks(orig),final_ranks=ranks(q))
    return z,info
def synth(d,k,low,trace=False,sorted_form=False):
    ns=11;b=7;J=d.shape[1];H=(len(d)+(1<<low)-1)>>low
    # Involutive nonlinear shear of two low wires. Pad only outside contract.
    a=np.arange(H<<low);h=a>>low
    twist=0 if low==3 and 192<H<=204 else 1+(k*5)%((1<<low)-1)
    idx=a^(twist*(((h&(h>>1))^((h>>1)&(h>>2)))&1))
    assert np.array_equal(idx[idx],a)
    D=np.pad(d,((0,len(a)-len(d)),(0,0)))
    if sorted_form:
        assert len(a)-len(d)==1 and low==3
        D[-1]=d[-1]^d[0]^d[1]
    D=D[idx]
    start=time.monotonic()
    terms,r,vals=plan(D,b,low,717+k*139)
    if trace:print('plan',k,J,low,H,r,len(terms),time.monotonic()-start,flush=True)
    cap=128-(ns+J*b)-((1<<low)-low-1)-1+(ns-low+1)
    want=cap-(ns-low+1)
    if low==4:
        size=max(23,(H-want)//2+2)
        for t in range(10):
            seed=16385+301*k+t
            try:
                base,events,stats=layer(H,ns,b,low,terms,seed,size,want,9,trace,twist,J)
                break
            except ValueError as ex:print('retry',k,t,ex,flush=True)
        else:raise ValueError('schedule exhausted')
    else:
        from triplet import table
        base,events,stats=table(H,J,terms,twist)
    w=Writer(ns,b,low,H,J)
    buf=w.emit(base,events,vals,terms)
    assert w.ccx==len(terms)+stats['high']+(1<<low)-low-1
    row=dict(k=k,selector=f'{low}+{11-low}',ccx=w.ccx,rank=r,hmr=w.meas,ops=len(w.lines),
             qubits=int.from_bytes(buf[20:24],'little'),pairs=len(terms),twist=twist,
             sha256=hashlib.sha256(buf).hexdigest(),**stats)
    print(k,'J',J,row['selector'],'CCX',w.ccx,'rank',r,'pairs',len(terms),'high',stats['high'],'seconds',round(time.monotonic()-start,2),flush=True)
    return row,buf
def compile_file(src,dst,J,low,mode='fold',limit=0):
    root=Path(dst);root.mkdir(exist_ok=True)
    z,info=gauge(src,J,mode)
    np.savez(root/'submission.npz',**z)
    print('gauge',info,flush=True)
    rows=[]
    for k,d in enumerate(deltas(z['angle_words'],J)):
        if limit and k>=limit:break
        row,buf=synth(d,k,low,trace=bool(limit),sorted_form=mode=='sorted')
        path=root/f'angle_k_{k}.kmb';path.write_bytes(buf)
        if limit:
            circ=prove.km.Circuit.from_file(path,11,7,J)
            print('symbolic test',prove.simulate(prove.parse(circ),len(d),cols(d,7),circ.num_qubits),flush=True)
        rows.append(row)
        Path(dst+'.compile.json').write_text(json.dumps(dict(J=J,loaders=rows,ccx=sum(h['ccx']for h in rows),gauge=info),indent=2))
    if limit:return
    assert len(list(root.iterdir()))==len(rows)+1
    archive(dst+'.zip',[(p,p.name)for p in root.iterdir()])
    print('cost',sum(r['ccx']for r in rows),hashfile(dst+'.zip'),flush=True)
    prove.run(dst)
if __name__=='__main__':compile_file(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],int(sys.argv[6]) if len(sys.argv)>6 else 0)
