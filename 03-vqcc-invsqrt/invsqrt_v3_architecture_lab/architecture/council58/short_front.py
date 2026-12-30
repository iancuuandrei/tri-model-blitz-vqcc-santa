# SPDX-License-Identifier: Apache-2.0
"""m=6: actual 35-wire frontend through both divisions and scale folding.
Consumes ordinary x. Preserves k and three residue bits until the inverse.
Its T implements both the small-input offsets and the high phase digit.
"""
from short_pair import *
from short_norm import norm_fwd_q35,norm_rev_q35
from audit_cost import count

def build_front(retire=False,use_u5=False):
    c=core.Tape(35)
    x=list(range(22));small=SPECS[0]['small_n']
    c.tag('NORM')
    blk=c.begin_block()
    flags=norm_fwd_q35(c,x,small)
    c.end_block(blk)
    ops,pool,live=c.ops,c.free[:],c.live
    c.ops=[]
    norm_rev_q35(c,x,flags,small,use_u5)
    c.blocks[blk]=c.ops
    c.ops,c.free,c.live=ops,pool,live
    assert flags==[22,23,25,29]
    c.reclaim([24])
    c.swap(24,25);c.swap(25,29)
    c.free_([29])
    c.tag('ROOT')
    core.root.st_root(c,x,6)
    c.tag('CENTRE')
    target=x[6:16];qs=x[16:22];cw=qs[0];cp=c.alloc()[0]
    c.cx(cw,cp);core.A.frame(c,cw,target)
    c.flip(qs)
    core.plus(c,[core.ONE,cp]+qs+[core.ONE],target)
    c.flip(qs);core.A.frame(c,cw,target);c.cx(cw,cp);c.free_([cp]);c.flip(qs)
    return pair(c,retire)

def run(quick=False):
    c,p,live=build_front()
    rev=c.rev(c.ops);db=front(0);n=0
    print(c.summary(),p,live,c.free,flush=True)
    split=next(i for i,tag,_ in c.tags if tag=='D1')
    for sl in batches(65536 if quick else N):
        x=np.arange(sl.start+1,sl.stop+1,dtype=np.int64)
        k,nn,q,dr=FD.norm_root_full_m(x,6,small_n=SPECS[0]['small_n'])
        s=core.K.Sim(len(x),35,seed=sl.start+1004)
        s.set_word(range(22),x);start=s.q.copy()
        s.run(c.ops,stop=split)
        assert np.array_equal(s.get_word(range(16),True),dr)
        assert np.array_equal(s.get_word(range(16,22)),q-64)
        assert np.array_equal(s.get_word(range(22,26)),k)
        s.run(c.ops,start=split)
        assert np.array_equal(s.get_word(p,True),db[sl]['p'])
        assert np.array_equal(s.get_word(range(16,22)),q-64)
        assert np.array_equal(s.get_word(range(22,26)),k)
        assert not s.q[c.free].any()
        s.run(rev)
        assert np.array_equal(s.q,start)
        phase=s.ang+(s.sign.astype(np.uint64)<<63)
        expect=(offset(x)+((k==8)|((k==9)&(x<=7))).astype(np.int64)).astype(np.uint64)<<61
        ix=np.flatnonzero(phase!=expect)[:12]
        if len(ix):raise ValueError((x[ix],k[ix],phase[ix]>>61,expect[ix]>>61))
        n+=len(x)
    cost=c.toffolis_exp()+c.toffolis_exp(rev)
    doc=dict(N=n,measured=c.summary(),products=cost,peak=c.peak,P_bits=len(p),
        physical_P_wires=p,dirty_after_P=live,free_after_P=c.free,
        scope='Actual x to P and inverse. Includes high T and offsets. Retains k[3] and three residues until inverse, no HO yet.')
    c.ops.extend(rev)
    print(doc,flush=True)
    if quick:return
    path=HERE/'m6_0/front_roundtrip.kmx'
    path.write_bytes(core.K.kmx_text(c,list(range(22))).encode())
    audit=count(path)
    assert audit['expected']==cost
    doc.update(kmx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),audit=audit)
    save('m6_0/front.json',doc)
if __name__=='__main__':run('--quick' in sys.argv)
