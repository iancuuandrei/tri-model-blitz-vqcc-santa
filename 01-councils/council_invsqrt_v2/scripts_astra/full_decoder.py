"""M1, both literal q+n and full q-only decoder. Complete branch coefficients."""
from decoder import *
def main():
    g=Graph(23)
    y=g.ins+[1]
    f=g.mul(y,y,48,square=True,bias=-(1<<25))[36:]
    a=Graph(34)
    u=[1]+a.ins[:12]+[1]
    r=a.add(a.mul(u,u,29,bias=1<<15,square=True),[0]*6+a.ins[12:]+[0])[17:]
    z,b=inverse(0)
    for x in chunks(32768):
        n,k=norm(x)
        d,Z,q,rem=root(n)
        replay(g,[(q>>2,23)],f,n>>10)
        replay(a,[(q>>13,12),(n,22)],r,n>>10)
        replay(z,[(Z-(1536**2<<6),28)],b,n>>10)
    forward=g.budget(f,50-23);rev=z.budget(b,50-28)
    peak=max(forward['Q'],rev['Q'],67)
    product=1149.5+forward['CCX']+rev['CCX']
    out=dict(q_only=forward,q_and_n=a.budget(r,72-34),reverse=rev,modulus_width=48,sign_residuals=0,n=N,
             Q=peak,CCX_equiv=product,score=peak*(product+price(17348404,33,1)),HMR=954+24+forward['HMR']+rev['HMR'])
    print(out)
    dump('full_decoder',out,[HERE/'decoder.py',HERE/'reflection.py',HERE/'xag.py'])
if __name__=='__main__':main()
