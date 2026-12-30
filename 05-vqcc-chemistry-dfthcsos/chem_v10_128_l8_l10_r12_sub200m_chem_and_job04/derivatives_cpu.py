# SPDX-License-Identifier: Apache-2.0
from soft_cpu import *
rng=np.random.default_rng(128)
x,q,e,w,o=read('106')
a=x[76:].copy()
v=rng.normal(size=a.shape)
v/=np.linalg.norm(v)
d,grad=fg(a,e,w)
h=.01
fd=((score(np.vstack((x[:76],a+h*v)),e,w)/1000)**2-(score(np.vstack((x[:76],a-h*v)),e,w)/1000)**2)/(2*h)
exact=float(np.sum(grad*v))
a=rng.uniform(-30.,30.,(43,5))
p=rng.integers(0,32,(43,5)).astype(float)
t=rng.normal(size=a.shape)
ds=[3,3,3,3,2]
f=lambda v:penalty(p,v,ds,MASKS[8])
h=1e-6
num=(f(a+h*t)[0]-f(a-h*t)[0])/(2*h)
ana=float((f(a)[1]*t).sum())
smooth=soft_parity(np.hstack((p,a)),{1:(16,MASKS[8])},{1:ds})
err=float(abs(smooth-f(a)[0]))
assert err<1e-9 and abs(num-ana)<1e-5 and abs(fd-exact)<1e-9
emit('derivatives',dict(soft_adjoint=ana,soft_central=float(num),soft_value_diff=err,angle_adjoint=exact,angle_central=fd))
