"""Drop-in exact costs for the four C=2 reverse partial banks used in MAIN.
The NW.fwd stage is byte-identical across old and new. New code accepts
all carry-debt bits, and returns identical data and signs for all assignments."""
from r2_roll import *
from r2_sign import program,run
import core as C
def partial7(src,tgt,debt,free,base):
    start=len(tgt)-7
    z=tgt[0];chain=[]
    b=Builder(src[start:],tgt[start:],None,free,base)
    for t in tgt:b.add('X',t)
    for i in range(1,start):
        x,y=src[i],tgt[i]
        b.add('CX',x,y);b.add('CX',x,z);b.add('CCX',z,y,x)
        if i+1 in debt:b.add('Z',x,b=debt[i+1])
        chain.append((x,y,z));z=x
    b.cin=z
    b.undo_add({j-start:v for j,v in debt.items() if j>start})
    for x,y,z in reversed(chain):
        b.add('CCX',z,y,x);b.add('CX',x,z);b.add('CX',z,y)
    b.add('X',tgt[0])
    for t in tgt:b.add('X',t)
    return b.text_fix()
def lane(w):
    src=([ONE]+list(range(w,w+7))+[ONE,None])[:w]
    tg=list(range(w));free=list(range(w+7,w+9))
    def tape():
        c=Tape(36);c.free=list(free);c.live=34;c.tag('BM')
        return c
    o=tape();C.plus(o,src,tg)
    fw=K.kmx_text(o,list(range(22))).splitlines()[23:]
    o.ops=o.rev(o.ops);pold=o.toffolis_exp()
    old=K.kmx_text(o,list(range(22))).splitlines()[23:]
    c=tape();d=NW.fwd(c,src,tg,None)
    assert K.kmx_text(c,list(range(22))).splitlines()[23:]==fw
    rv=partial7(src,tg,d,c.free,1000)
    x=np.arange(1<<(w+7),dtype=I)
    oldprog=program(fw+old)
    assert not np.any(run(oldprog,x))
    proof=verify(fw+rv,words(x,w+7)+[0,0],len(x))
    fwd=c.toffolis_exp()
    assert pold+fwd-proof['products']==.125
    simt=km.Circuit('\n'.join(fw+rv))
    t=0
    for i in range(0,len(x),1024):
        s=km.Simulator(batch_size=1024,seed=i+17,counting_operations=True);s.clear_for_shot()
        a=x[i:i+1024]
        for j in range(w+7):s.write_across_shots(km.q(j),((a>>j)&1).astype(bool))
        s.do(simt)
        for j in range(w+9):assert np.array_equal(s.read_across_shots(km.q(j)),(a>>j)&1)
        assert not s.read_phase_flipped_across_shots(out=int)
        t+=s.operation_statistics().num_toffoli_like
    return dict(front=fwd,old_reverse=pold,new_reverse=proof['products']-fwd,proof=proof,all_inputs=len(x),
                sim_draw=t/len(x),static=simt.operation_statistics().num_toffoli_like,HMR_static=sum(v.startswith('HMR') for v in fw+rv),
                original_HMR=sum(v.startswith('HMR') for v in fw+old),original_static=sum(v.startswith('CCX') for v in fw+old),
                new=rv,forward=fw)
def main():
    result={}
    for w in (8,9,10):
        result[w]=lane(w);print(w,{k:v for k,v in result[w].items() if k not in ('new','forward')},flush=True)
    for label in ('lane','cut'):
        table=load(HERE/f'r2_meter_{label}.json');occurrences=[]
        for tag,tgt,src,cin,Cf,Cr,prod,rev in table['rows']:
            if tag not in ('BM_HEAD','BM') or Cr!=2:continue
            w=len(tgt);case=result[w]
            assert src[0]==ONE and cin==None and src[8:]==[ONE,None][:w-8] and len(set(src[1:8]+tgt))==7+w
            assert case['front']==prod and case['old_reverse']==rev
            occurrences.append(dict(tag=tag,width=w,tgt=tgt,source=src,save=.125))
        assert len(occurrences)==4
        result[label]=occurrences
    report('partial',result,[LS/'core.py',HERE/'r2_roll.py',HERE/'r2_meter_cut.json',HERE/'r2_meter_lane.json'])
if __name__=='__main__':main()
