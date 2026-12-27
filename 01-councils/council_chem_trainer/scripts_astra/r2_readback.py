"""Independent FP64 tiled readback of all six price fixtures, masked completions and small S2 tables."""
from ledger import *
def verify76(M,x,w):
    i,j=np.tril_indices(76);s=np.sqrt(1.+(i!=j))
    Y=np.vstack([g.T@((u[:,i]*u[:,j])*s) for g,u in zip(w,x.reshape(*w.shape[:2],76))])
    f=0.
    for a in range(0,len(i),64):
        e=Y[:,a:a+64].T@Y-M[a:a+64]
        f+=np.vdot(e,e)
    return 1000*np.sqrt(f)
def read76():
    M,A,g0=official_packed()
    out={};source=json.loads((HERE/'r2_fresh.json').read_text())['tables']
    for pct in [0,10,17,25,30,20]:
        fn=HERE/f'r2_words76_{pct}.npz'
        assert sha(fn)==source[str(pct)]['sha']
        z=np.load(fn,allow_pickle=False);a=z['words'].astype(int);e=z['edges']
        u,dead=decode(a,e);q=np.load(HERE/f'r2_completion_{pct}.npy',allow_pickle=False)
        v,_=decode(q,e)
        if pct in (0,20):assert np.max(abs(abs(np.sum(u*v,axis=1))-1))<2.e-12
        val=verify76(M,u[76:],z['w']);changed=verify76(M,v[76:],z['w'])
        out[pct]=dict(raw=val,changed=changed,dead=dead,peak=peak())
        print(pct,val,changed,dead,peak(),flush=True)
    save('r2_readback.json',dict(data=out,peak=peak()))
def read24():
    from engine import M,ids,model,step
    out=[]
    for stem in ['main','stride','check','extra','long','replica']:
        path=HERE/('r2_'+stem+'.json')
        if not path.exists():continue
        for row in json.loads(path.read_text())['trials']:
            for key,ext in [('base',''),('polish','_pair')]:
                if key not in row:continue
                q=HERE/('r2_'+row['tag']+ext+'.npz');h=sha(q)
                assert h==row[key]['sha']
                z=np.load(q,allow_pickle=False)
                assert np.all(z['q']%z['st']==z['off'])
                v=np.zeros((120,24));v[:,0]=1.
                for (p,c),b in zip(z['edges'],z['q'].T):
                    t=b*step;v[:,c]=v[:,p]*np.sin(t);v[:,p]*=np.cos(t)
                e=np.linalg.norm(model(v,z['w'])[-1])*1.e3
                out.append([q.name,e,abs(e-row[key]['e'])])
    assert max(r[2] for r in out)<1e-8
    print('24-orbital rechecks',len(out),max(r[2] for r in out),flush=True)
    save('r2_checked.json',dict(data=out,peak=peak()))
if __name__=='__main__':
    if 'small' not in sys.argv:read76()
    read24()
