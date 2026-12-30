"""Refit exact integer phase angles after the Boolean choice and emit artifacts."""
from threshold import *
from model import ft,finish

def refit_phase():
    tab,_=unpack(choice())
    w=np.empty(N,np.int64);e=np.empty(N,np.int64);tol=np.empty(N,np.int64)
    for x in test_batches():
        k,n,q,d,g=inputx(x)
        out=first9(g,d,tbl=tab)
        word=finish(x,out)
        target,tm=reference(x)
        ix=slice(int(x[0]-1),int(x[-1]))
        w[ix]=word
        e[ix]=((word.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
        tol[ix]=tm
    sol=ft.fit(w,e,tol)
    assert sol['min_slack']>0 and sol['actual_failed']==0
    sol['inputs']=N
    sol['observable_sha256']=hashlib.sha256(w.astype('<i8').tobytes()).hexdigest()
    assert sol['observable_sha256']==read(HOME/'selected_phase.json')['observable_sha256']
    save('angles.json',sol)
    print('margin',sol['min_slack'],'cost',sol['charge'],flush=True)

@contextmanager
def final_rule():
    with selected():
        old=assemble.read
        def read_angle(p):
            if p==HOME/'phase.json':return read(HOME/'angles.json')
            return old(p)
        try:
            assemble.read=read_angle
            yield
        finally:assemble.read=old

def candidate(cap):
    return adapt(cap,choice())

def emit_final(cap):
    with final_rule():
        return assemble.publish('q'+str(cap),cap,cap>=39,candidate,fitted_inverse)

if __name__=='__main__':
    if '--fit' in sys.argv:refit_phase()
    for arg in sys.argv[1:]:
        if arg.isdigit():emit_final(int(arg))

