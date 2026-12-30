# SPDX-License-Identifier: Apache-2.0
"""Match every 19-gate call of the pinned ledger to the new controller.
Check the routing on every six-bit value, with independent incoming columns.
Existing 19-gate calls are interface fixtures at this test layer."""
from events36 import events
from wide36 import *
import router36 as rt
def price():
    es=events()
    routes=read(ROOT/'receipts/routes.json')['VERIFIED']
    known={d['name']:d['kind'] for d in routes['routes']}
    baseline=Counter();new=Counter()
    observed=[]
    assert len(es)==195
    for i,((key,kind,account),(v,amount)) in enumerate(zip(rt.schedule(),es,strict=True)):
        stage=v.split()[0];assert amount==19
        assert key[:2]=={'converter':'S3','converter_return':'S3','synthesis_return':'S2','extract':'S1','extract_return':'S1'}[stage]
        if key in known:assert known.pop(key)==kind
        else:assert kind=='kept' or key.startswith('S2.')
        assert (kind=='kept')==v.endswith('phase')
        assert (kind=='npclose')==('_body' in v)
        assert (kind=='recover_gated')==(' stream ' in v or ' finish ' in v)
        assert (kind=='phase6_out')==(' inverse_closed ' in v and v.endswith(('inverse12','dispatch')))
        if kind=='phase6_in':assert 'leaf_div' in v
        if key.startswith('S3.upper.'):
            assert 'multi_div' not in v and 'source_reentry' not in v
            if key.endswith('stream'):assert 'single' in v
        if key.startswith('S3.lower.'):
            assert 'source_to_payloads' not in v and 'divide_deferred' not in v
            if key.endswith('stream'):assert 'single' not in v
        t=19 if kind in ('phase6_out','kept') else 15
        observed.append(dict(i=i,key=key,kind=kind,account=account,source=v,T=t))
        baseline[stage]+=19;new[stage]+=t
    assert not known
    saved=baseline-new
    assert saved=={'extract':120,'converter':96,'converter_return':192,'synthesis_return':132,'extract_return':124}
    return observed,dict(saved)
class Fixture:
    def __init__(self):
        self.s=g.ExactGateSim(list(X),64,6,6)
        self.n=0;self.masks=set();self.maxmask=0
    @property
    def num_allocated_qubits(self):return self.s.live
    def alloc_qubits(self,n):assert n==1;return [self.s.alloc(n)]
    def alloc_bits(self,n):
        self.n+=n
        t=[-i for i in range(self.n-n+1,self.n+1)];self.masks.update(t)
        self.maxmask=max(len(self.masks),self.maxmask)
        return t
    def free(self,l):
        if l[0]<0:
            for i in l:self.masks.remove(i)
        else:self.s.release(list(l))
    def bit_store(self,m,b):assert b is False and len(m)==6
    def hmr(self,q,mid):
        i=self.s.hmr(q,False)[0]
        self.s.hmr_targets[mid]=self.s.hmr_targets.pop(i)
        self.s.hmr_paid[mid]=self.s.hmr_paid.pop(i)
    def ccx(self,a,b,c):self.s.ccx(a,b,c)
    def cx(self,a,b):self.s.cx(a,b)
    def cz(self,m,x):
        assert m in self.masks;self.s.pay_z(m,x)
    def ccz(self,m,x,y):
        assert m in self.masks;self.s.pay_cz(m,x,y)
def old(b,x,keep=False):
    for i,z in enumerate(b.after):b.s.v[x[i]]=z
    return None
_base=rt.Adapter
def check(rows,damage=False):
    import types
    sys.modules['kickmix']=types.SimpleNamespace(array=list)
    class Audit(_base):
        def settle(self,records):
            for m in records:self.b.s.settle([m[0]])
            super().settle(records)
    rt.Adapter=Audit
    frames={};v=Fixture();r=rt.Router(old)
    labels=sorted(set(e['account'] for e in rows))
    for e in rows:
        key,kind,k=e['key'],e['kind'],e['account']
        a=labels.index(k)+1
        # A bijection of all 64 inputs per account. No source-specific
        # dispatch in the router. Reverse and repeated sources are separate.
        values=[fm(1+a%63,y^(a%64)) for y in range(64)]
        if k.startswith('p') and key.endswith('.undo') or k.startswith('x') and key.endswith('.undo'):
            values=[INV[y] for y in values]
        if damage and e['i']==70:values=[y^1 for y in values]
        cur=columns(values);v.after=columns([INV[t] for t in values])
        v.s.v[:6]=cur
        T=v.s.t_count()
        result=r.narrow(v,list(range(6)),kind=='kept')
        assert v.s.v[:6]==v.after
        if e['T']==15:
            assert v.s.t_count()-T==15
            for m in result:v.free(m)
        if kind in ('npclose','recover_gated'):
            v.s.v[:6]=cur
            r.settle_local(v,list(range(6)))
        assert v.s.live==6 and v.s.peak==12
        assert len(v.masks)==len(v.s.hmr_targets)
    assert not v.masks and not r.after and not r.local
    v.s.check_clean()
    assert v.s.next_mid==166*13 and v.s.t_count()==166*15
    return dict(counters=dict(r.counts),peak_groups=r.peak,peak_classical_leaf_bits=v.maxmask,changed_T=v.s.t_count(),
        checked=v.s.hmr_checked_lanes,records=v.s.next_mid,events=r.log,ops=dict(v.s.ops))
def main():
    rows,budget=price()
    j=check(rows)
    try:check(rows,True)
    except AssertionError as e:
        assert 'HMR sign mismatch' in str(e)
        negative=str(e)
    else:raise AssertionError
    print('VERIFIED',budget,j['counters'],j['peak_classical_leaf_bits'],negative,flush=True)
    save('abi',dict(rows=rows,controller=j,local_savings=budget,negative=negative),
       scope='Interface tests, archived order, every live mask. 32 formerly conditional norm rebuilds always executed. 14 S1 second-head returns and 15 retained children left unchanged.',
       raw_static_difference=sum(budget.values()),mean_penalty_rebuild=32*15/64,
       isolated_after_penalty=sum(budget.values())-32*15/64)
if __name__=='__main__':main()
