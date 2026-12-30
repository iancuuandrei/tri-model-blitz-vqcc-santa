# SPDX-License-Identifier: Apache-2.0
"""Universal phase correction on the tenth AND and a physical
three-inverse replay. All tickets paid on current live qubits."""
import leaf36 as leaf
from narrow36 import *
def verify_full():
    oracle=read(ROOT/'receipts/delayed.json')['VERIFIED']['best']['plan']
    assert [tuple(s[k] for k in ('a','b','update','erase','later','append')) for s in oracle]==leaf.PLAN15
    s=g.ExactGateSim(list(X),64,6,6)
    saved=[]
    def dump(s,wires):saved.extend(s.v[i] for i in wires)
    debt=leaf.inplace15(s,list(range(6)),dump)
    assert s.v[:6]==Y and s.peak==12
    terms=saved+[a&b for a,b in combinations(saved,2)]
    d=matrix(terms);assert len(d)==63
    assert ls(terms,leaf.MASK_NONZERO)==(1<<64)-2
    assert len(terms)==78
    # Test all 63 truth basis vectors. Every function on nonzero
    # inputs is their linear combination. The constant sign is separate.
    for j in range(1,64):assert ls(terms,solve(d,1<<j))==1<<j
    assert [i for i in range(64) if leaf.inverse14(i)!=INV[i]]==[]
    return dict(truth_rank=len(d),lambda_rows=len(terms),basis_masks=63,
          one_debt_records=len(debt),XOR_cost_zero=leaf.MASK_NONZERO.bit_count(),
          nonzero_tag=leaf.MASK_NONZERO)
def chain(x,mutate=None):
    n=len(x);ini=planes(x,12);s=g.ExactGateSim(ini,n,12,12)
    C=norm(x);expected=planes(C,6);inv=planes(INV6[C],6)
    base=list(range(12))
    h=make(s,base)
    assert [s.v[i] for i in h]==expected
    tags=[];count=Counter()
    def zero(s,wires):
        # One independent coefficient of a previously measured zero
        # indicator. Global minus on its 1-branch is classical.
        zz=s.phase
        s.phase^=s.one
        count['neg']+=1
        mask=leaf.MASK_NONZERO
        if mutate=='zero':mask^=mask&-mask
        for i,k in enumerate(wires):
            if mask>>i&1:s.z_ext(k,s.one);count['Z']+=1
        for i,(l,r) in enumerate(combinations(wires,2),len(wires)):
            if mask>>i&1:s.cz(l,r);count['CZ']+=1
        assert zz^s.phase==planes((C==0).astype(np.int32),1)[0],'wrong zero coefficient'
        tags.append(zz^s.phase)
    first=leaf.inplace15(s,h,zero)
    assert [s.v[i] for i in h]==inv
    if mutate=='wrong_word':leaf.pay(s,h,first)
    second=leaf.inplace15(s,h,zero)
    assert [s.v[i] for i in h]==expected
    leaf.pay(s,h,first)
    third=leaf.inplace15(s,h,zero)
    assert [s.v[i] for i in h]==inv
    leaf.pay(s,h,second)
    s.apply_linear(h,g.quad_basis(6)['to_ops'])
    mids=s.hmr(h)
    old=make(s,base)
    assert [s.v[i] for i in old]==expected
    leaf.pay(s,old,third)
    # Exhaustive mask comparison against ONE actual 4-CCX branch.
    cold=[s.v[i] for i in old]
    for mask in range(1,64):
        if mask==1:sim=s;q=old
        else:sim=g.ExactGateSim(cold,n,6,6);q=list(range(6))
        val=g.emit_phase_inv6_checked(sim,q,mask,sim.one)
        assert val==ls([s.hmr_targets[m]for m in mids],mask)
        if not mask&(mask-1):s.hmr_paid[mids[mask.bit_length()-1]]=val
        if mask>1:sim.check_clean()
    s.settle(mids)
    s.erase_norm_hmr(base[:6],base[6:],old,delta,6)
    assert s.v[:12]==ini and s.phase==xsum(tags)
    s.check_clean()
    assert s.peak==24 and s.t_count()==79 and s.hmr_checked_lanes==s.next_mid*n
    return dict(inputs=n,T=s.t_count(),additional=12,peak=s.peak,ops=dict(s.ops),zero_controls=dict(count),
       zero=int((C==0).sum()),checked=s.hmr_checked_lanes,extra=62*4*n,errors=0)
def main():
    ver=verify_full();arr=np.arange(4096,dtype=np.int32);full=chain(arr)
    bad=[]
    for mode in ('zero','wrong_word'):
        try:chain(arr,mode)
        except AssertionError as e:
            bad.append(str(e));assert 'wrong zero' in str(e) or 'HMR sign mismatch' in str(e)
        else:raise AssertionError
    print('VERIFIED',ver,full,bad,flush=True)
    # Native tower coordinates. Sources cover all 64 norm values in the
    # exhaustive run, then real incoming values at S2 return position 0.
    x,v,groups=data('--fast' in sys.argv)
    real=chain(x)
    print('VERIFIED full chain',real,groups,flush=True)
    save('chain',dict(universal=ver,all_inputs=full,observed=real,negative=bad,groups=groups),
       scope='Isolated sequence C, inverse(C), C, inverse(C), then restored C. Proves the phase contracts, not actual wiring of different caller frames. The weighted inputs come from S2 slot zero.')
if __name__=='__main__':main()
