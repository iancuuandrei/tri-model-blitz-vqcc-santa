from r2_verify import *
def narrow(m,Q):
    c=Tape(Q);c.tag('post')
    c.alloc(4)
    d=list(range(22-m));v=list(range(22-m,22))
    try:
        c.tag('D1')
        ext=c.alloc()[0];c.cx(d[-1],ext)
        D=front.divider(c,d+[ext],v,19-2*m,5,25-m,0)
        c.tag('D2')
        P=front.divider(c,D,v,22-2*m,2,25-m,0)
        return dict(stages=c.summary(),products=c.toffolis_exp()+c.toffolis_exp(c.rev(c.ops)))
    except Exception as exc:
        return dict(fail=repr(exc),stage=c.tags[-1][1],live=c.live,clean=len(c.free))
if __name__=='__main__':
    out={f'm{m}Q{q}':narrow(m,q) for q in (32,33,34,35) for m in (4,5,6)}
    print(out);save('narrow',out)