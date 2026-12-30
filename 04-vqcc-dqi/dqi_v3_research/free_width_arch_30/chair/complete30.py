# SPDX-License-Identifier: Apache-2.0
"""R30. An unbroken exact gate simulation, starting with the 840 raw wires.
No dependency on the prepared tape at runtime, no gate choices from the oracle.
Use a read-only comparison at the tape boundary in both directions.
"""
from source30 import *
from triple30 import extra,plain_family
from conjugate import rotated
import fast30
class Full:
    kernel=None
    family=staticmethod(plain_family)
    @classmethod
    def synth(cls,s,reg):
        w=reg[::-1]
        fast30.enter(s)
        a=s.ops.copy();cls.f=transform(s,w,False,cls.kernel)
        cls.opf=dict(s.ops-a)
        fast30.leave(s)
        compare(s,w,cls.oracle);assert not s.hmr_targets and s.live==840
        out,ticket=column(s,w)
        return out,ticket,0
    @classmethod
    def undo(cls,s,reg,ticket):
        w=reg[::-1]
        uncolumn(s,w,ticket)
        compare(s,w,cls.oracle);assert not s.hmr_targets and s.live==840
        a=s.ops.copy()
        fast30.enter(s)
        cls.b=transform(s,w,True,cls.kernel)
        fast30.leave(s)
        cls.opb=dict(s.ops-a)
        if cls.kernel is None:assert cls.f==cls.b
def make(quick,tape):
    assert tape
    if quick:
        _,pair,raw,oracle,desc=extra(True,True)
        t=A.ref.all_digits(A.sq(raw[:,::-1].T.astype(np.int32)))[0].T.astype(np.uint16)
        assert sha(t)==desc['reference_tape_sha']
        del desc['series_input_digits'],desc['prepared_q_digits']
    else:
        t,pair,raw,oracle,desc=rotated(False,True)
        desc['reference_tape_sha']=sha(t)
    Full.oracle=t
    return raw,pair,raw,oracle,dict(desc,prepared_q_digits=0,raw_moments=70)
def check(quick):
    d,op=ready()
    a=integrated(quick,True,880,kernel=op,folded=Full,make_input=make,gain=gains(),
         word_oracle=(lambda t:stress_oracle(d,t)) if quick else (lambda t:word(d,t)))
    prev=load(TRIAL/'receipts'/'triple30.json')['VERIFIED']['challenge' if quick else 'physical']
    for k in ('raw_sha','reference_tape_sha','pair_sha','padded_sha','scan_sha','opening','scan'):
        assert json.loads(json.dumps(a[k]))==prev[k],k
    assert a['raw_sha']==a['source_sha']
    assert Full.f['total_T']==(465701 if Full.kernel is None else 434262)
    cut=a['ledger'].copy()
    cut['column']-=Full.f['total_T'];cut['undo_column']-=Full.b['total_T']
    assert cut==dict(column=33337,convert=43562,scan=43971,restore=49484,undo_column=46261)
    assert a['total_T']==sum(cut.values())+Full.f['total_T']+Full.b['total_T']
    assert a['lifetimes']['scan']['pending']==972+2040
    a.update(source_forward=Full.f,source_return=Full.b,ops_f=Full.opf,ops_b=Full.opb,suffix=cut)
    del Full.oracle
    return a
def main(tag='complete30',src='source30'):
    c=check(True)
    if '--fast' in sys.argv:return
    q=check(False)
    for k in ('lifetimes','HMR','ledger','ops_f','ops_b','source_forward','source_return'):
        assert c[k]==q[k],k
    rep=load(TRIAL/'receipts'/(src+'.json'))['VERIFIED']
    assert rep['forward']==q['source_forward'] and rep['backward']==q['source_return']
    save30(tag,dict(physical=q,challenge=c),
         'Connected raw data, both directions, 1/3 steps and last pivot repair. Sample-only, no universal claim on longer jumps or earlier singularities. The R28 opening is verified independently as a linear phase. No official score or candidate.')
if __name__=='__main__':main()
