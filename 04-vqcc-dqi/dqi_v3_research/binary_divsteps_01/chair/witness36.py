# SPDX-License-Identifier: Apache-2.0
"""Independent bit-mask comparison on the four diagnosed errors.
Use recorded unshifted mask+syndrome hashes and check all 4,095 positions."""
from dual36 import *
import math
def law():
    k=np.arange(36,dtype=np.float64)
    t=np.sqrt(k[1:]*(4096-k[1:]))
    w=np.linalg.eigh(np.diag(k*(64/math.sqrt(2016*2080)))+np.diag(t,1)+np.diag(t,-1))[1][:,-1]
    return (w/np.linalg.norm(w))**2
def digest(a):return hashlib.sha256(a.astype('<u2').tobytes()).hexdigest()
def get(r):
    seed=int(hashlib.sha256((r['origin']+r['salt']).encode()).hexdigest(),16)
    ids=np.random.SeedSequence(seed,pool_size=8).generate_state(3200,dtype=np.uint64).reshape(400,2,4)
    gen=np.random.default_rng(int.from_bytes(ids[r['batch'],0].tobytes(),'little'))
    ws=gen.choice(36,size=256,p=law())
    mask=gen.integers(0,4096,size=(256,4095),dtype=np.int64)[r['lane']].astype(np.int32)
    assert digest(mask)==r['masks_sha256']
    for i,w in enumerate(ws):
        if not w:continue
        pos=gen.choice(4095,size=w,replace=False)
        val=gen.integers(1,4096,size=w,dtype=np.int64).astype(np.int32)
        if i==r['lane']:
            assert w==r['weight']
            obs=np.zeros(4095,np.int32);obs[pos]=val
            S=P.moments_batch(P.EXP[pos,None],val[:,None])[0]
            assert digest(S)==r['syndrome_sha256']
            assert phase(mask,obs)==r['phase']
            return obs,mask,S
    raise AssertionError
def phase(mask,values):return int(np.bitwise_count(mask&values).sum())%2
def ev(c,x):
    y=np.zeros_like(x)
    for u in reversed(c):y=M(y,x)^u
    return y
def check4():
    entries=[]
    for name in ('008850d0c956-engine-2','008850d0c956-engine-4','e1dee6e5f471-engine-1'):
        for row in read(ROOT/'tmp'/('diagnose-'+name+'.json')):entries.append(row['sample'])
    f=modified();output=[]
    table=P.build_76_tables()
    for r in entries:
        actual,mask,S=get(r)
        d=r['d'];k=r.get('exponent',0)
        s=M(S,P.EXP[(d*np.arange(1,71))%4095])
        for _ in range(k):s=P.SQ[s]
        eq(s,np.array(r['shifted']))
        fail,D,N,*_=f(s[:,None],first_test=1)
        assert not fail[0]
        K,events=batch(D,N)
        x=P.EXP[(((np.arange(4095)+d)<<k)%4095)]
        assert len(set(map(int,x)))==4095
        den=M(M(x,ev(table['U'],x)),P.SQ[ev(polys[0][:,0],x)])
        assert np.all(den)
        active=ev(D[:,0],x)==0
        # A repeated locator root would not allow the simple-root identity.
        assert ev(D[1::2,0],P.SQ[x])[active].all()
        amp=np.where(active,M(ev(K[:,0],x),P.INV[den]),0)
        for _ in range((12-k)%12):amp=P.SQ[amp]
        eq(amp,actual)
        assert phase(mask,amp)==r['phase']
        nonzero=np.flatnonzero(amp)
        edited=mask.copy();edited[nonzero[0]]^=int(amp[nonzero[0]])&-int(amp[nonzero[0]])
        assert phase(edited,amp)!=r['phase']
        output.append(dict(batch=r['batch'],lane=r['lane'],source=r['origin'],weight=r['weight'],
            old_phase=r['phase'],fixed_phase=phase(mask,amp),changed_mask=phase(edited,amp),
            raw_mask_sha256=digest(mask),words_sha256=digest(amp),field_shift=d,k=k,
            active=int(active.sum()),effective=len(nonzero),transpose=dict(events)))
    return dict(observed=output,amplitude_checks=4095*len(output),phase_errors=0,amplitude_errors=0,
        negative_phase_controls=len(output),source=sha(Path(__file__)))
if __name__=='__main__':
    data=check4()
    print('VERIFIED',[(x['batch'],x['lane'],x['effective'],x['fixed_phase']) for x in data['observed']])
    save('witness36',data,scope='Four original native errors, including the repeated official input when available. Mathematical extraction and full phase comparison only. The circuit files do not contain this correction.')
