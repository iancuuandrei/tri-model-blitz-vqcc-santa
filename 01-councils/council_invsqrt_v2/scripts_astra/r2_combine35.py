"""Verify the C=2 LIFT splice inside the 35-wire active HO. Prove the
splice by equal forward streams and identities on all 2^15 assignments,
then exercise the composite HO over its entire care set on native Kickmix."""
from r2_ho import issue, K, folded
from r2_roll import *
from r2_fuse import cost
from r2_sign import program,run
import re
def go():
    c,lines,tgt,cut,sm=issue(35)
    fw=load(HERE/'r2_roll.json')['9']
    def expand(ops):
        old=c.ops;c.ops=ops
        try:return K.kmx_text(c,list(range(22))).splitlines()[23:]
        finally:c.ops=old
    def ix(sub):
        start,=[i for i in range(len(lines)) if lines[i:i+len(sub)]==sub]
        return start
    def rename(line):
        q=list(range(7,18))+[29,30,33,31,32,34]
        def rep(m):
            k=int(m[2])
            if m[1]=='q':return 'q'+str(q[k])
            return 'b'+str(k+46 if k<9 else k+200)
        return re.sub(r'([qb])(\d+)',rep,line)
    def back(line):
        q=list(range(7,18))+[29,30,33,31,32,34]
        return re.sub(r'q(\d+)',lambda m:'q'+str(q.index(int(m[1]))),line)
    old=expand(c.blocks[6])
    start=ix(old[:15])
    # Kmx_text allocates ANDE bits after the explicitly numbered HMRs.
    old=[re.sub(r'b(\d+)',lambda m:'b'+str(int(m[1])+16 if int(m[1])>=62 else int(m[1])),s) for s in old]
    assert ix(old)==start
    a=[rename(s) for s in fw['text_forward']]
    b=[rename(s) for s in fw['text_reverse']]
    f=ix(a)
    assert f+len(a)<=cut<=start
    # Compare both inverses on precisely the incoming forward debt bits.
    x=np.arange(1<<15,dtype=I)
    oldprog=program(list(map(back,a+old)))
    assert not np.any(run(oldprog,x))
    proof=verify(list(map(back,a+b)),words(x,15)+[0,0],len(x))
    assert proof['products']==28.3828125
    new=lines[:start]+b+lines[start+len(old):]
    bill=cost(lines)
    oldbill=cost(old)
    newbill=bill['products']-oldbill['products']+proof['products']-10
    print('bill',bill,oldbill,proof,newbill,flush=True)
    assert newbill==143.6328125
    assert max(map(int,re.findall(r'q(\d+)','\n'.join(new))))==34
    pp=np.flatnonzero(np.unpackbits(np.fromfile(HERE/'r2_P.bin',dtype=np.uint8),bitorder='little')).astype(I)
    assert len(pp)==447324
    ps=sx(pp,19)
    u=2*ps+folded.correction()[(ps>>7)+2048]
    r=0
    compiled=[km.Circuit('\n'.join(w)) for w in (new[:cut],new[cut:])]
    for i in range(0,len(pp),4096):
        sl=slice(i,i+4096);p=pp[sl]
        sim=km.Simulator(batch_size=len(p),seed=i+156,counting_operations=True)
        sim.clear_for_shot()
        for j in range(19):sim.write_across_shots(km.q(j),((p>>j)&1).astype(bool))
        for g,ids,y in zip(compiled,[tgt,list(range(19))],[u[sl],p]):
            sim.do(g)
            for j in range(35):
                expect=((y>>ids.index(j))&1) if j in ids else np.zeros(len(p),bool)
                assert np.array_equal(sim.read_across_shots(km.q(j)),expect)
        assert not sim.read_phase_flipped_across_shots(out=int)
        r+=sim.operation_statistics().num_toffoli_like
    return dict(Q=35,distinctP=len(pp),sampled_mean=r/len(pp),expected=newbill,old=oldbill,splice_proof=proof,
        forward_cut=cut,forward_row=f,reverse_row=start,old_len=len(old),new_len=len(b),
        static=sum(g.operation_statistics().num_toffoli_like for g in compiled),
        HMR_static=sum(v.startswith('HMR') for v in new),stages=[99.75,13+3.5+18.3828125,9],residuals=0)
if __name__=='__main__':
    d=go()
    print(d)
    report('combine35',d,[HERE/v for v in ('r2_ho.py','r2_ho.json','r2_roll.py','r2_roll.json','r2_fuse.py','r2_P.bin')]+[LS/'folded.py'])
