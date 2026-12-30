"""Reproduce the price experiments with frozen numeric inputs and a full circuit."""
from whole import *
from compact import build_compact
from multiply import compact_keep,retained
from streaming import keep,build_stream
from wide import build_wide
import argparse

variants={
    'q36':(36,lambda c,p:build_compact(c,p,3,1)),
    'q54':(54,compact_keep),
    'q71':(71,retained),
    'q76':(76,retained),
    'first':(36,build_narrow),'wide':(83,build_wide),
    'keep57':(57,lambda c,p:keep(c,p,False)),'keep59':(59,keep),'keep71':(71,keep),
    'stream56':(56,build_stream),'stream57':(57,build_stream)
}
def build(name):
    w,fn=variants[name]
    c,d=create(fn,w)
    assert w==d['peak']
    verify(c,8192)
    d.update(variant=name,numeric_sample=8192)
    st=[row for row in d['stages'] if row[0] not in (
        'NORM_ROOT_CENTRE','DIV1','DIV1_RESIDUAL','RELEASE','DIV2_LINEAR','DIV2_RESIDUAL','FOLD_K',
        'BM_HEAD','BM','BM_TAIL','END')]
    p0,p2=[next(v[3]+v[4] for v in st if v[0]==key)for key in ('PAIR0','PAIR2')]
    f=sum(v[3]for v in st);r=sum(v[4]for v in st)
    outside=c.toffolis_exp()-f-r
    assert outside==1286
    d['correction']=dict(pair0=p0,pair2=p2,selected_pair_subtotal=p0+p2,
                          fwd=f,reverse=r,total=f+r,other_arithmetic=outside,
                          strict_limit_at_width=58000/w-fit['charge']-outside)
    emit(c,d,name)
    print(name,d['correction'],flush=True)
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('names',nargs='*')
    opts=args.parse_args()
    for name in opts.names or ['q36','q54','q71','q76']:build(name)

