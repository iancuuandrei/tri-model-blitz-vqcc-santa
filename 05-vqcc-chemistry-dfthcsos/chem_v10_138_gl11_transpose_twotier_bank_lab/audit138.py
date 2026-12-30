# SPDX-License-Identifier: Apache-2.0
"""Independent restriction checks on saved inputs to all raw and KMB runs."""
from projection import *
def verify(q,base,stiff,settings):
    A=len(q)
    prev=np.zeros((A,5),dtype='u1')
    assert not np.any((q^(q>>1))&32)
    count=0
    for j,(s,(K,m,L)) in enumerate(zip(stiff,settings)):
        x=q[:,5*j:5*j+5]
        assert s.sum()==K
        mask=s[np.arange(A)%128]
        assert np.array_equal(x[mask],base[:,j*5:j*5+5][mask])
        y=x^prev
        assert not np.any(y[~mask]&((1<<(6-m//5))-1))
        if L<12:
            # For each excluded legal monomial use parity of its subcube,
            # without matrix inversion or the compiler's Mobius transform.
            for val in ORDER[L:]:
                i=int(val)
                if i*128>=A:continue
                n=min(A-i*128,128)
                col=np.zeros((n,5),'u1')
                for t in range(i+1):
                    if (t&i)==t:col^=y[128*t:128*t+n]
                assert not np.any(col[~s[:n]])
        count+=int((~mask).sum())
        prev=x
    return count
def run():
    chem=0;cells=0;families=0
    tabs={r:Table(r) for r in inputs}
    for r,fi,nj,mode,m,L in cases():
        t=tabs[r];q,js=t.make(fi,nj,m,L)
        rec=json.loads(Path('raw',label(r,fi,nj,mode,m,L)+'.json').read_text())
        assert hashlib.sha256(q.tobytes()).hexdigest()==rec['projected']
        masks=np.ones((15,128),bool);masks[js]=t.z['stiff'][fi].T[js]
        settings=[(msk.sum(),m,L) if j in js else (128,30,15) for j,msk in enumerate(masks)]
        cells+=verify(q,t.q,masks,settings);chem+=1
    for f in Path('circuits').glob('*/pass.json'):
        info=json.loads(f.read_text());a=info['A']
        with np.load(f.parent/'words.npz') as z:
            q=z['q']
            assert info['words_sha256']==hashlib.sha256(q.tobytes()).hexdigest()
            base=tabs[11 if a==1473 else 15].q[:a]
            cells+=verify(q,base,z['stiff'],z['settings'])
            families+=1
    save('audit.json',dict(chemistry_tables=chem,families=families,soft_cells=cells,violations=0,peak_bytes=peak()))
    print(chem,families,cells,peak())
if __name__=='__main__':run()
