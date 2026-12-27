from core import *
from survey import *
from h1 import upper,fold
from residue import rebuild
from folded import correction as old
def predict():
    p=np.arange(-262144,262144,dtype=np.int64)
    t=p>>7
    H=exact(5,-2,14)
    cb=pieces(5)[-1]
    print('cube',cb[2048::128],cb[0:2048:128])
    for h in [H, old(),exact(4,-2,14),exact(4,-3,14),exact(5,-4,13)]:
        u=p*2+h[t+2048]
        keep=(u<524288)&(u>=-524288)&((u^p)>=0)
        q=u>>8
        k=q-t
        for T in (t,q):
            c=Tape(36);c.tag('TEST');c.alloc(9)
            upper(c,list(range(12)),[12,13],[14,15])
            z=fold(c,list(range(12)),5)
            rebuild(c,z+[16,12],17)
            s=K.Sim(len(p),36)
            s.set_word(range(12),T)
            s.set_word([12,13],k)
            s.set_word([16],u>>7)
            s.run(c.ops)
            print('bad',np.sum(keep&((s.get_word([14,15])-1)!=(k>>2))),np.sum(keep&(s.get_word([17])!=((k>>1)&1))), 'k',k.min(),k.max(),flush=True)
if __name__=='__main__': predict()

