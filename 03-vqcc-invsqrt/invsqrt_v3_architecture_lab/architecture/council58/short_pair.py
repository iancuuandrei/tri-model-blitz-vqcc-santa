# SPDX-License-Identifier: Apache-2.0
"""Join the two front divisions at 35 wires with actual residuals retained.
A complete reversible block from (delta,v,k) through P and back, without
free flags or early scratch release. No claim of composition with HO.
"""
from short_div1 import *
from gate_level_verify import emit_tapered_odd_div

def pair(c=None,retire=False):
    c,d,r1=build(c,retire)
    q,r2=emit_tapered_odd_div(c,d,list(range(16,22)),6,11,19,1,tag_name='D2')
    p=q[::-1]
    c.flip(p[:-1])
    if retire:return c,p,r2
    c.tag('FOLD')
    c.cx(p[1],p[0]);c.ccx(25,22,p[1]);c.cx(p[1],p[0]);c.cx(25,p[0])
    return c,p,r1+r2
def run():
    c,p,live=pair()
    rev=c.rev(c.ops)
    assert c.peak==35 and len(live)==3 and len(c.free)==2
    db=front(0);hist=np.zeros(8,np.int64);done=0
    for sl in batches():
        x=np.arange(sl.start+1,sl.stop+1,dtype=np.int64)
        k,n,q,dr=FD.norm_root_full_m(x,6,small_n=SPECS[0]['small_n'])
        s=core.K.Sim(len(x),35,seed=sl.start+4401)
        s.set_word(range(16),dr);s.set_word(range(16,22),q-64);s.set_word(range(22,26),k)
        initial=s.q.copy();s.run(c.ops)
        observed=s.get_word(p,True);target=db[sl]['p']
        ix=np.flatnonzero(observed!=target)[:5]
        if len(ix):raise ValueError((x[ix],observed[ix],target[ix]))
        hist+=np.bincount(s.get_word(live),minlength=8)
        assert np.array_equal(s.q[16:26],initial[16:26]) and not s.q[c.free].any()
        s.run(rev)
        assert np.array_equal(s.q,initial) and not s.ang.any() and not s.sign.any()
        done+=len(x)
    cost=c.toffolis_exp()+c.toffolis_exp(rev)
    doc=dict(N=done,measured=c.summary(),products=cost,peak=c.peak,P_bits=len(p),
        physical_P_wires=p,dirty_after_P=live,residues=hist.tolist(),free_after_P=c.free,
        scope='Supplied delta, v and four scale bits. Retains three low bits and k[3] until inverse. HO and early release still to implement.')
    c.ops.extend(rev)
    path=HERE/'m6_0/divisions_roundtrip.kmx'
    path.write_bytes(core.K.kmx_text(c,list(range(26))).encode())
    from audit_cost import count
    audit=count(path)
    assert audit['expected']==cost
    doc.update(kmx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),audit=audit)
    print(doc,flush=True)
    save('m6_0/pair.json',doc)
if __name__=='__main__':run()
