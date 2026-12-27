# SPDX-License-Identifier: Apache-2.0
"""A repeated hidden sign label bank supplies six free address functions.
The first transition generates all labels. The last restores padding zeros.
"""
from loader import *
from triplet import table
import chainproof
def labels(a):
    x=a>>3
    return np.stack([(x&mask==mask).astype(np.int64) for mask in [3,5,6,7,192]]+
                    [((x&8!=0)&(x<192)).astype(np.int64)],axis=-1)
def plant(src,J,sort):
    z=dict(np.load(src+'.npz',allow_pickle=False))
    extra={}
    if sort:
        from relabel import reindex
        extra=reindex(z)
    E=z['tree_edges'];org=z['angle_words']
    s=np.zeros((len(org),76),np.int64);out=org.copy()
    labs=labels(np.arange(len(org)))[:,:J]
    assert int(z['brot'])==7
    for k in reversed(range(75)):
        p,c=E[k];a=s[:,p];v=s[:,c]
        h=(org[:,k]*(1-2*(a^v)))%128
        flip=(h>>6)^labs[:,k%J]
        out[:,k]=h^(flip<<6)
        s[:,p]=a^flip
    assert (out>>6==labs[:,np.arange(75)%J]).all()
    dead=deadmask(org,E);pre=out.copy()
    for k in range(J,75):out[dead[:,k],k]=out[dead[:,k],k-J]
    if sort:out=(out&~1)|(pre&1)
    assert np.array_equal(deadmask(out,E),dead)
    u=decode(out,E);err=float(abs(u-(1-2*s[:,:1])*decode(org,E)).max())
    assert err<1.e-13 and np.all(out%2==org%2,where=~dead)
    assert np.max(abs(decode(org,E)[76:]-z['U'].reshape(-1,76)))<1.e-13
    z.update(U=u[76:].reshape(z['U'].shape),angle_words=out)
    return z,dict(relabel=extra,mode='invariant',gauge_edits=int((org!=pre).sum()),dead=int(dead.sum()),dead_edits=int((out!=pre).sum()),max_signed_deviation=err)
def compile_chain(src,name,J=6,sort=False,limit=0):
    root=Path(name);root.mkdir(exist_ok=True)
    z,info=plant(src,J,sort)
    np.savez(root/'submission.npz',**z)
    print(info,flush=True)
    rows=[]
    for k,d in enumerate(deltas(z['angle_words'],J)):
        if limit and k>=limit:break
        H=(len(d)+7)//8;twist=1+(k*5)%7
        a=np.arange(H*8);h=a>>3
        idx=a^(twist*(((h&(h>>1))^((h>>1)&(h>>2)))&1))
        assert np.array_equal(idx[idx],a)
        G=labels(np.arange(H*8))[:,:J]
        num=min(J,75-J*k) if k else 0
        extras={11+7*j+6:sum(int(v)<<i for i,v in enumerate(G[::8,j])) for j in range(num)}
        D=np.pad(d,((0,len(a)-len(d)),(0,0)))
        D[len(d):]=d[-1]
        if sort:D[-1]=d[-1]^d[0]^d[1]
        # Extend all noncontractual cells in the final bank consistently.
        # A pure bank invariant remains outside the mixed output columns.
        assert not np.any(D[:,:num]>>6)
        if k==0:assert np.array_equal(D>>6,G)
        terms,r,vals=plan(D[idx],7,3,717+k*139)
        base,events,stats=table(H,J,terms,twist,extras)
        w=Writer(11,7,3,H,J)
        buf=w.emit(base,events,vals,terms)
        path=root/f'angle_k_{k}.kmb';path.write_bytes(buf)
        row=dict(k=k,selector='3+8',ccx=w.ccx,rank=r,hmr=w.meas,ops=len(w.lines),
             qubits=int.from_bytes(buf[20:24],'little'),pairs=len(terms),twist=twist,invariant_controls=num,
             sha256=hashlib.sha256(buf).hexdigest(),**stats)
        print(k,row,flush=True)
        rows.append(row)
        Path(name+'.compile.json').write_text(json.dumps(dict(J=J,loaders=rows,ccx=sum(h['ccx']for h in rows),gauge=info),indent=2))
    if limit:return
    assert len(list(root.iterdir()))==len(rows)+1
    archive(name+'.zip',[(p,p.name)for p in root.iterdir()])
    print('cost',name,sum(r['ccx']for r in rows),hashfile(name+'.zip'),flush=True)
    chainproof.run(name)
if __name__=='__main__':compile_chain(sys.argv[1],sys.argv[2],int(sys.argv[3]),'sorted' in sys.argv[4:])
