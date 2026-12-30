"""Final rule for a single conditional linear term plus Boolean cubes."""
from joint_search import *
import decoder_fit
import close_boolean as assemble
import shift,decode,fastsquare
from contextlib import contextmanager

def choice():
    return read(HOME/'candidates.json')[6]

def validate():
    net=choice()
    tbl,n=unpack(net)
    _,_,phase=decoder_fit.tune(tbl)
    assert phase['min_slack']==net['margin']
    save('selected_phase.json',phase)
    lo,hi=decoder_fit.raw(tbl)
    print('conflicts',np.sum(lo>hi),flush=True)
    assert np.all(lo<=hi)
    np.savez(HOME/'selected_limits.npz',lo=lo,hi=hi)
    save('selected.json',net)

@contextmanager
def selected():
    tab,n=unpack(choice())
    old_asm=assemble.rule
    old_lim=decode.compose_chi
    def coeff():
        data=np.load(HOME/'selected_limits.npz')
        lo,hi=data['lo'],data['hi']
        b=wrap(np.arange(512),9)
        pred=((3*(2*b+1)**2+128)>>8)[:,None]+4*np.where(b[:,None]<0,-1,1)*np.arange(2)
        err=np.clip(pred,lo,hi)-pred
        return [(int(b[i]),int(j),int(err[i,j])) for i,j in np.argwhere(err)]
    orig_read=assemble.read
    def sel_read(p):
        if p==HOME/'phase.json':return orig_read(HOME/'selected_phase.json')
        return orig_read(p)
    try:
        assemble.rule=shift.rule=decode.rule=lambda:tab
        decode.compose_chi=coeff
        assemble.read=sel_read
        yield
    finally:
        assemble.read=orig_read
        assemble.rule=shift.rule=decode.rule=old_asm
        decode.compose_chi=old_lim

def inverse(cap):
    oldv=decode.vector
    oldf=decode.square
    try:
        def low(c,controls,targets,fn,*args,**kw):
            assert len(targets)==2 and choice()['method']=='upper'
            from fastlogic import vector_fast
            vector_fast(c,controls,targets,fn,root=choice()['binary_tree'])
            c.flip(targets)
            cond_add(c,controls[13],controls[4:6],targets)
            c.flip(targets)
        decode.vector=low
        decode.square=fastsquare.greedy_square
        return decode.recovery(cap)
    finally:
        decode.vector=oldv
        decode.square=oldf

def launch(name,cap,keep):
    with selected():
        def f(n):return adapt(n,choice())
        x=next(test_batches(False))
        shift.check_shift(f(cap),x)
        if not keep:decode.check_decoder(inverse(cap),x)
        return assemble.publish(name,cap,keep,f,inverse)

if __name__=='__main__':
    if '--fit' in sys.argv:validate()
    if '--clean' in sys.argv:launch('clean36',36,False)
    if '--keep' in sys.argv:launch('carry43',43,True)

