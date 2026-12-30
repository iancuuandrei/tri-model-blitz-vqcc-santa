# SPDX-License-Identifier: Apache-2.0
"""Measure stage-local sensitivity by island and prefix. No fitting."""
from project96 import *
checkenv()
def loss(name):
    folder=HERE/'arms'/name
    c=json.loads((folder/'config.json').read_text())
    a=HERE/'runs'/c['source_run']
    z=dict(np.load(a/'base.npz'))
    w=z['W'];q=z['angle_words'];e=z['tree_edges'];o=z['H2_I']-w.sum(1)
    raw=Raw();raw.dual()
    u,y,res,g,h=derivatives(raw,q[76:],w,e)
    H=raw.base-unpack(o.ravel()@y)
    g1,h1=prices1(q[:76],H,e)
    h=np.vstack([.45*h1,h]);g=np.vstack([.45*g1,g])
    order=c['order'];perm=c['edge_order']
    post,d,_=frame(q[order][:,perm],e[perm],OFF)
    alt=np.load(folder/'projected.npz')['angle_words']
    move=bank.signed(alt)-bank.signed(post)
    g=g[order][:,perm]*d;h=h[order][:,perm]
    cost=(h*move**2+g*move)*4*(np.pi/64)**2*1.e6
    print(name,sum(cost[:76].ravel()),sum(cost[76:].ravel()),(c['trace'][-1]))
    for ch in c['chains']:
        lo=5*ch['start'];hi=5*ch['stop']
        print(lo,hi,round(cost[:76,lo:hi].sum(),2),round(cost[76:,lo:hi].sum(),2),round(np.sum(np.abs(cost[76:,lo:hi]).sum(1)>0.08),2))
for name in sys.argv[1:]:loss(name)
