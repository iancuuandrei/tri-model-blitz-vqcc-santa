# SPDX-License-Identifier: Apache-2.0
"""R36c isolated chart. Check every basis pair of the pairing, all point
labels and all field elements. Exercise all three new exceptional rows."""
from routes36 import *
import coordinate36 as C
from cases36 import cases,classify
def evalword(order,v):
    for i,j in order:v^=((v>>i)&1)<<j
    return v
class Matrix:
    def __init__(self,n):
        self.v=list(range(n));self.g=[]
    def cx(self,l,h):
        assert l!=h
        self.g.append((l,h))
def proof():
    k=C.select()
    perms=C.choices()
    assert k==9 and perms[0]==(0,54,9)
    F=C.synth(k);Ft=[(j,i)for i,j in F];order=[C.phi(i,k)for i in range(4096)]
    assert sorted(order)==list(range(4096))
    dual=[evalword(Ft,j)for j in range(4096)]
    assert all(evalword(F,i)==order[i] and evalword(F[::-1],order[i])==i and evalword(Ft[::-1],dual[i])==i for i in range(4096))
    for i in range(12):
        for j in range(12):
            assert (order[1<<i]&dual[1<<j]).bit_count()%2==(i==j)
            assert order[P.smul(1<<i,1<<j)]==P.smul(order[1<<i],order[1<<j])
    assert all(order[int(P.EXP[i])]==int(P.EXP[(i*(1<<k))%4095]) for i in range(4095))
    # Verify actual wire targets of push and pop. Expose both S and E
    # ids to the verifier, checking that supports stay disjoint.
    S=[list(range(i*12,(i+1)*12)) for i in range(70)]
    E=[list(range(840+i*12,840+(i+1)*12)) for i in range(4095)]
    m=Matrix(0);new=C.push(m,S,E,k);st=len(m.g)
    assert all(new[(i<<k)%4095]==E[i] for i in range(4095))
    C.pop(m,S,new,k)
    assert len(m.g)==st*2==449820
    v=[1<<(i%12)for i in range(4165*12)]
    for j,(a,b) in enumerate(m.g):
        assert a//12==b//12
        v[b]^=v[a]
        if j==st-1:
            for regs,M0 in ((S,order),(E,dual)):
                for w in regs:
                    for b1 in range(12):
                        assert sum((v[q]>>b1&1)<<j for j,q in enumerate(w))==M0[1<<b1]
    assert v==[1<<(i%12)for i in range(4165*12)]
    ok=[]
    for r in cases():
        a=classify(r,chart.places())
        q=classify(r|dict(shifted=[order[i]for i in r['shifted']]),chart.places())
        assert not a.get('regular') and q['regular']
        ok.append(dict(batch=r['batch'],lane=r['lane'],w=r['weight'],origin=r['origin'],
            salt=r['salt'],failing=a.get('failed') or [a['zero_at_level'],a['zero_denominator']],
            fixed=q['regular'],control_sha256=r['syndrome_sha256']))
    return dict(choices=perms,power=k,wire_checks=len(m.g),paired_columns=144,field_columns=144,
        true_labels=4095,field_values=4096,delta_T=0,delta_Q=0,new_measurements=0,regressions=ok),np.array(order,dtype=np.int32),np.array(dual,dtype=np.int32)
def weighted(a,dual):
    fn,slots=onebatch()
    batch=2048;fast='--fast' in sys.argv
    tape=np.load(LAB/'free_width_arch_06/tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    z={}
    rng=np.random.default_rng(361507)
    for tag,arr in [('weighted',tape[:2048 if fast else 102400,:70]),('historical',tape[102400:102414,:70]),('directed',tape[102414:,:70])]:
        total=bad=0;counts=Counter();paid=0
        for i in range(0,len(arr),batch):
            inp=arr[i:i+batch].T.astype(np.int32)
            x=a[inp]
            mask=rng.integers(0,4096,size=inp.shape,dtype=np.int32)
            # Heterogeneous pairings with all 70 independent coefficients.
            assert np.array_equal(np.bitwise_count(inp&mask)%2,np.bitwise_count(x&dual[mask])%2)
            rr,n,err=routes(fn,slots,x,False)
            total+=n;bad+=err
            for r in rr:
                counts[r.where]+=int(np.count_nonzero(r.source!=r.restore))
                if r.where!='phase6_out':paid+=testcase(r.source,r.restore,False)
        z[tag]=dict(seen=len(arr),admitted=total,matched_errors=sum(counts.values()),s3_singular=bad,sign_checks=paid)
        print('VERIFIED',tag,z[tag],flush=True)
    return z
def main():
    ver,f,d=proof()
    print('VERIFIED operation',ver['choices'],ver['regressions'],flush=True)
    z=weighted(f,d)
    assert z['weighted']['admitted']==z['weighted']['seen']
    assert z['weighted']['s3_singular']==0 and not z['weighted']['matched_errors']
    save('chart',dict(proof=ver,groups=z),
       scope='Public change of coordinates, every measurement of each changed S1/S3 leaf. Moves the exceptional set and preserves its mass on uniform support, without ruling out new singularities.')
if __name__=='__main__':main()
