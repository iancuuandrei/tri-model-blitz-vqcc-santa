# SPDX-License-Identifier: Apache-2.0
"""R32 three-level alphabet. Examine every two-threshold classifier on
the actual cyclic ending residue with independently chosen U0, including
an arbitrary extra translation on the scale-zero restriction."""
from rotation import *
def split(v):
    # Ordered by y1 followed by signed t=7 residue in [-4,3].
    # Each endpoint is reachable through reversible arithmetic; no float.
    return ((v&2)<<2)+((1-(v&1))^1)*4
def arrays(code):
    f=BASE/f'scratch/r32last_{code}.bin';R=get('key12',code)
    if not f.exists():
        t=records(code);taps=read('key12_basis')['model']['taps']
        a=f.with_suffix('.partial')
        with a.open('xb') as fd:
            for i in range(1048575,N,32768):
                s=slice(i,min(i+32768,N))
                q=t['q'][s].astype(I);u=t['U'][s].astype(I);lo=express(t[s],taps)
                b0=R['W'][s];b1=R['V'][s]
                assert np.all(R['k'][s]==0)
                V,T=main4(q,u^lo^1)
                assert np.all(V==b1)
                x=((b0&3).astype('u1')<<2)|R['r'][s]
                y=((b1&3).astype('u1')<<2)|(T&3).astype('u1')
                np.column_stack([x,y]).astype('u1').tofile(fd)
        assert a.stat().st_size==2*(N-1048575)
        a.replace(f)
    return R,np.memmap(f,mode='r',dtype='u1').reshape(-1,2)
def use(t,signals,code):
    start=1048575;sy=signals[:,0];sf=signals[:,1]
    sel=[];d=read('key12_basis')['model']['fit']['mods']
    base=t[start:];b0=base['W'];b1=base['V']
    # Select legal constraints on both the frontier and the tails of
    # every symbol pair. Later use a rational dual on this subset.
    same=(b0>>2)==(b1>>2)
    H=np.array([i*16+j for i in range(16)for j in range(16)])
    ids=(sy.astype('u2')<<4)+sf
    er=np.empty(len(b0),I)
    T=refs()[start:,1].view(I)
    for i in range(0,len(b0),32768):
        sl=slice(i,i+32768)
        er[sl]=((b0[sl]<<28)-refs()[start:,0][sl]).view(I)+subset_sum(b0[sl],d)
    eqs=[]
    for h in np.unique(ids[same]):
        j=np.flatnonzero(same&(ids==h))
        eqs.append((int(h>>4),int(h&15),len(j)))
        for sign in (-1,1):
            risk=T[j]-sign*er[j]
            sel+=j[worst_rows(risk,35)].tolist()
    z=np.unique(sel);a=b0[z];b=b1[z];X=sy[z];Y=sf[z]
    T=T[z];e=(((a>>2)<<30)-refs()[start+z,0]).view(I)
    assert np.all((a>>2)==(b>>2))
    print('start',code,len(z),eqs,flush=True)
    records=[];seen=set()
    # The sixteenth-state ordering covers two blocks of eight residues.
    for u in range(1,15):
        for v in range(u+1,16):
            p=np.where(X<u,0,np.where(X<v,1,2))
            j=np.flatnonzero(p==np.where(Y<u,0,np.where(Y<v,1,2)))
            # The three indicators at k=0 span 1, [p=1], [p=2].
            # Grant a free constant as well as unconstrained lower weights.
            W=(a>>2)|((p==1).astype(U)<<24)|((p==2).astype(U)<<25)
            M=(W&~np.uint64(1<<23))
            # The implicit leading bit y25 supplies the intercept for k0.
            r=solve_lp(W[j],e[j],T[j],26)
            records.append([round(r['upper']),u,v,len(j)])
    records.sort(reverse=True);print('top',records[:8],flush=True)
    best=[]
    for _,u,v,_ in records[:7]:
        p=np.where(X<u,0,np.where(X<v,1,2))
        j=np.flatnonzero(p==np.where(Y<u,0,np.where(Y<v,1,2)))
        W=(a>>2)|((p==1).astype(U)<<24)|((p==2).astype(U)<<25)
        b=solve_lp(W[j],e[j],T[j],26,True)
        best.append(dict(a=u,b=v,upper=b['bound'],mods=b['mods'].tolist(),dual=[[int(z[j[i]]+start+1),s,k]for i,s,k in b['dual']]))
    dump('ternary_'+str(code),dict(code=code,variables=26,scope='k=0 only, identical groups and labels under either U0, unpriced independent offsets, first 35 extremes per sign/pair',classes=eqs,records=records,top=best))
if __name__=='__main__':
    code=int(sys.argv[1]);use(*arrays(code),code)
