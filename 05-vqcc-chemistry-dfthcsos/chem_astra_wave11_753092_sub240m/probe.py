from refit import *
if not Path('G.npz').exists():np.savez('G.npz',*reference_data())
ref=list(np.load('G.npz').values())
for a in ['guarded','green']:
 m=Metric(dict(np.load(a+'.npz')),ref)
 x=m.x0.copy()
 _,f,inf,J,g,k=m.eval(x)
 h=m.info[-1]; eig=m.info[1]; print(a,inf,m.match,np.diff(eig).min())
 tgt=np.array([min(inf['e1'],.01999982),min(inf['e2'],.01999982),3.91489815])
 for s in [0,1e-6,1e-4,.001,.1,1]:
  y=x-s*linfit(J,f-tgt).reshape(x.shape)
  _,a,info=m.eval(y,0,False)
  print(s,a-f,np.linalg.norm(m.info[-1]-h),np.max(abs(m.info[1]-eig)),np.flatnonzero(m.info[0]!=m.match))
