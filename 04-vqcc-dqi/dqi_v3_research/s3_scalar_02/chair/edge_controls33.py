# SPDX-License-Identifier: Apache-2.0
"""Nonweighted original port and two controls for the scalar test."""
from edge33 import *
import patterns
def main():
    pattern=read(ROOT/'receipts/patterns.json')['VERIFIED']
    excluded={j for xs in pattern['first_zero']['directed'].values() for j in xs}
    good=[];bad=None;covered={}
    for name,i,x in chunks(True):
        if name=='weighted':break
        reason,d,p,_,_=P.run_76_batch(x.T.astype(np.int32))
        if name=='directed':
            j=pattern['examples']['13']['row']
            assert not reason[j]
            bad=(d[:,j:j+1].astype(F.Z),p[:,j:j+1].astype(F.Z))
        use=np.array([j for j,t in enumerate(reason) if not t and (name!='directed' or j not in excluded)])
        covered[name]=len(use)
        good.append(np.vstack([d[:,use],p[:,use]]).T.astype(F.Z))
    assert covered=={'historical':14,'directed':270} and len(excluded)==320
    a=np.vstack(good);b=a.copy()
    b[:,36:]=solve(a.T[:36],a.T[36:],Counter())[0].T
    x,y,k=patterns.fixtures()
    v=run(np.vstack([a,x]),np.vstack([b,y]),program)
    assert v['total_T']==read(HERE/'receipts/edge.json')['VERIFIED']['total_T'] and v['peak_Q']==889
    covered["synthetic"]=len(x);covered["patterns"]=k
    assert v['total_T']==145764
    # Intentionally omit the first nonzero quadratic phase payment.
    class DropOne(g.ExactGateSim):
        removed=False
        caught=False
        def pay_cz(self,m,i,j):
            if not self.removed and self.v[i]&self.v[j]:
                self.removed=True;return
            return super().pay_cz(m,i,j)
        def settle(self,ids,*args,**kw):
            if self.removed and any(self.hmr_targets[i]!=self.hmr_paid[i] for i in ids):
                self.caught=True
            return super().settle(ids,*args,**kw)
    w=[list(range(i,i+12)) for i in range(0,852,12)]
    s=DropOne(list(model.pack(a.T))+[0]*13,len(a),24,865)
    try:program(s,w,False)
    except AssertionError:assert s.removed and s.caught
    else:raise AssertionError('missing payment escaped')
    # A true valid row after synthesis, outside the two-clock promise.
    d,p=bad
    st=Counter();K=solve(d,p,st)[0]
    assert max(gap for n,gap in st)==13
    z=np.vstack([d,p])
    t=g.ExactGateSim(list(model.pack(z))+[0]*13,1,24,865)
    status='no rejection'
    try:
        program(t,w,False)
        model.equal(t,w[:36]+model.order(w)[36:][::-1],np.vstack([d,K]))
    except AssertionError as e:
        status='failed on unsupported jump'
        why=str(e)[:160]
    assert status!='no rejection'
    print('VERIFIED old cases',covered,'negative phase',s.caught,'gap13',status,why)
    write_result('edge_controls',dict(measured=v,additional=covered,bad_payment_detected=s.caught,
        excluded_directed=len(excluded),gap13=dict(directed_index=pattern['examples']['13']['row'],
        status=status,diagnostic=why,word_identity_passed=True)),
        scope='The physical circuit does not handle arbitrary degree drops. Negative controls are not successful candidate rows.')
if __name__=='__main__':main()
