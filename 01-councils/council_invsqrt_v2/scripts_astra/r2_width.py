"""Literal isolated stage attempts at Q35 and Q36. No full serialization."""
from r2_env import *
import traceback
sys.path.insert(0,str(LS))
import core as C,front,folded,bm,endpoint,scale,oracle
def tape(q,n):
    c=C.Tape(q);c.variant='root'
    c.alloc(n-22)
    return c
def section(q,st):
    refs={'normroot':22,'div1':26,'div2':28,'FIVE':29,'LIFT':29,'MAIN':30,'END':34,'fold':29}
    c=tape(q,refs[st])
    ans={}
    try:
        if st=='normroot':front.front_start(c)
        if st=='div1':front.div1(c,list(range(15)),list(range(15,22)))
        if st=='div2':front.div2(c,list(range(18)),list(range(18,25)))
        if st=='FIVE':folded.h1(c,list(range(19)))
        if st=='LIFT':
            def loaded(c,P):
                return P[7:],P[:7],c.alloc(2)
            fn=folded.low_words
            try:
                folded.low_words=loaded
                folded.h1(c,list(range(19)))
            finally:folded.low_words=fn
        if st=='MAIN':bm.mainstage(c,list(range(20)),list(range(20,27)))
        if st=='fold':
            c.fold_e_phase=c.bit()
            scale.saturate(c,list(range(4)),list(range(4,22)),list(range(22,29)))
        if st=='END':
            c.top_measure=c.bit();c.scale_debt=c.bit();c.low_debt=c.bit()
            c.owed={14:c.bit(),15:c.bit()}
            endpoint.endpoint(c,[31,32,33],list(range(24,31)),list(range(24)),oracle.config('root'))
        ans['stages']=c.summary()
        ans['success']=True
    except Exception as e:
        ans.update(success=False,error=str(e),kind=type(e).__name__,failure_stage=c.tags[-1] if c.tags else None,
                   trace=[(Path(t.filename).name,t.lineno,t.name) for t in traceback.extract_tb(e.__traceback__)[-5:]])
    return dict(**ans,peak=c.peak,rows=c.rows)
def uniform(cap,w):
    c=tape(33+cap,33);c.tag('row')
    C.plus(c,[C.ONE]+list(range(7))+[C.ONE],list(range(7,7+w)))
    return dict(prices=c.rows[0][-2:],counts=Counter(o[0] for o in c.ops),peak=c.peak)
def main():
    report0={}
    for q in (35,36):
        report0[q]={}
        for st in ('normroot','div1','fold','div2','FIVE','LIFT','MAIN','END'):
            z=section(q,st)
            print(q,st,z.get('stages',z.get('error')),z.get('trace',[])[-2:])
            report0[q][st]=z
    rows={w:{b:uniform(b,w) for b in (1,2,3,4)} for w in (8,9,10)}
    print('adders',{w:{c:d['prices'] for c,d in z.items()} for w,z in rows.items()})
    report('width',dict(isolated=report0,rows=rows),deps(LS))
if __name__=='__main__':main()
