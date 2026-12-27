"""Price isolated forward/inverse blocks, never assemble a benchmark circuit."""
from pathlib import Path
import sys,json,psutil
B=Path(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike')
ch=sys.argv[1]=='44'
sys.path.insert(0,str(B/('invsqrt_astra_wave11_62837_sub58k/src' if ch else 'invsqrt_astra_wave10_m6_dd_q35')))
import core,front
from core import Tape,ONE,row
def summary(c):
    summary=c.summary()
    return dict(stages=summary,products=sum(a+b for _,_,_,a,b in summary),rows=[[nm,len(t),free,C,f,b] for nm,t,src,cin,free,C,f,b in c.rows],live=c.live)
def pre(m,Q):
    c=Tape(Q);c.variant='root'
    result={}
    try:
        if ch:
            from folded import h1
            from scale import saturate
            F,d,v=front.front_start(c)
            D=front.div1(c,d,v);P=front.div2(c,D,v)
            result['front']=summary(c)
            F=saturate(c,F,P,v)
            result['scale']=summary(c)
            u=h1(c,P)
            result['ho']=summary(c)
        else:
            F,v,P=front.emit(c,m,neg=1,rule=0,f1=5,f2=2)
            result['front']=summary(c)
    except Exception as exc:
        result.update(error=repr(exc),stage=c.tags[-1][1] if c.tags else None,live=c.live,clean=len(c.free))
    return result
def suffix(m,Q,s,ks,sh,f,rule):
    c=Tape(Q)
    # Position t assigned a DATA wire. Extend at the negative rows.
    w=s+m+3;v=list(range(m));reg=list(range(m,m+w))
    try:
        c.tag('EXACT')
        c.alloc(m+w+ks-22)
        r=dict(enumerate(reg))
        div=[ONE]+v+[ONE]
        for t in range(s-1,-sh-1,-1):
            if t==-1:c.tag('TAIL')
            b=t+m+3
            if -f<=t<0:r[t]=c.alloc(1)[0]
            lo=max(t,-f);j=lo-t
            tgt=[r[i] for i in range(lo,b)]
            if j==0:
                row(c,r[b],div,tgt)
            else:
                if j==1:ref=r[b]
                if rule=='a' and j<=2:
                    front.tail(c,r[b],div,tgt,j,ref,0)
                else:front.tail(c,r[b],div,tgt,j,ref,0 if rule=='n' else 9)
        return summary(c)
    except Exception as exc:return dict(stage=c.tags[-1][1],error=repr(exc),live=c.live,clean=len(c.free))
def rows(m,spare):
    c=Tape(22+spare);c.tag('ROW')
    span=m+3
    v=list(range(span,span+m));s=span+m
    try:
        row(c,s,[ONE]+v+[ONE],list(range(span)))
        return summary(c)['stages'][0][-2:]
    except Exception as exc:return repr(exc)
if __name__=='__main__':
    out={}
    if ch:
        for Q in (34,35,36):
            u=pre(7,Q)
            out[str(Q)]=u
            print('44',Q,{k:v['stages'] if type(v)==dict else v for k,v in u.items() if k!='scale'})
    else:
        for m in (4,5,6,7):
            table={i:rows(m,i) for i in range(1,8)}
            out[f'rows{m}']=table
            print(m,table)
            for Q in (33,34,35,36):
                u=pre(m,Q)
                out[f'd{m}Q{Q}']=u
                if 'front' in u:
                    print('front',m,Q,u['front']['stages'],u['front']['products'])
                else: print('front',m,Q,u)
            for Q in (33,34,35):
                for ks in (1,2,3,4):
                    for op,sh,f,rule in [('L2',m,0,'r'),('L3',m-1,0,'r'),('L2g',m,1,'a'),('L3g',m-1,1,'a'),('neon',m,0,'n')]:
                        s=26-2*m
                        z=suffix(m,Q,s,ks,sh,f,rule)
                        out[f'd{m}Q{Q}k{ks}'+op]=z
                        if Q==34 and ks in [2,3] and op in ['L2','L3','L2g']:print(m,Q,ks,op,z.get('stages',z.get('error')),z.get('products'))
    out['peak']=psutil.Process().memory_info().peak_wset
    print('peak',out['peak'])
    Path('r2_cells_'+sys.argv[1]+'.json').write_text(json.dumps(out,indent=2)+'\n')