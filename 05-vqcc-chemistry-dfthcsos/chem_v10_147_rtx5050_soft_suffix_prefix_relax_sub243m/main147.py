# SPDX-License-Identifier: Apache-2.0
from fast142 import *
from campaign142 import prior
def car98(n):
    G=[0x091408FEE18E91B818E3F3E8,0x15D5246F1AA370047292DDF8,0x00C3D5E1DD5F1DA363F79E7E,0x1D657DDFF1A1977E5D02EB16,0x129EE798A204DB88FC6DBB84]
    return np.array([[(x>>(i//16))&1 for x in G] for i in range(n)],'u1')
alg.make_car5_rows=car98
def project147(n,layout,lam):
    costs=[279]+14*[270]
    for j,(_,m,L) in layout.items(): costs[j]=({12:176,13:185,14:194}.get(L,125+5*m))
    return dict(status='PROJECTED',ccx=costs,total=sum(costs),score=lam*405*((6245 if current==35 else 6439)+2*sum(costs)))
repair142.price=project147
def layout144(name):
    if name.startswith('H4'):ms={3:20,4:20,6:20};ls=[8,10,12,14]
    else:ms={4:20,5:20,7:20,8:20};ls=[10,12,14]
    if name.startswith('H2'):ms[3]=22
    return {**{j:('trellis',m,15) for j,m in ms.items()},**{j:('coset',16,12) for j in ls}}
def rescue(p,name):
    src=Path('inputs/'+name+'.npz')
    q,e,w,o=load(src)
    layout=layout144(name)
    check(q,car98(len(q)),layout)
    log('free',name=name,free=np.where(~mask(layout))[0].tolist())
    return repair(p,src,layout,q,'rescue_'+name,dict(mode='prefix',src=name),relax=True,cycles=3,iters=230)
def main():
    global current
    mt=monitor()
    try:
        guard142.start135()
        activate()
        p=Problem()
        current=35
        for name in sys.argv[1:]:
            if name in ['H2B335','H4full35','H135','H4full37']:
                current=int(name[-2:])
                if not Path('receipts/rescue_'+name+'.wave.json').exists():rescue(p,name)
            else:
                import strike147
                current=int(name[-2:])
                strike147.run(p,name)
        del p
    finally:
        try:guard142.release135('147')
        finally:stop_evt.set();mt.join()
if __name__=='__main__':main()
