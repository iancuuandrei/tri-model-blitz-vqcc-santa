# SPDX-License-Identifier: Apache-2.0
"""Differentiable 3-bit specialization of D-CHEM-0024. Radians in and out."""
import ctypes as ct
import apex,device92
from apex import np,gpu,cpu,t,STEP,N
from bound94 import Bounded
from locks94 import rref
CUDA=r'''
extern "C" __global__ void sig95(const double *a, double *bits, int n) {
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n*75) return;
 double x=a[i]*16., s,c;
 sincos(x,&s,&c);
 double c2=c*c-s*s,s2=2*c*s;
 double c3=c2*c-s2*s,s3=c2*s+s2*c;
 double c4=c2*c2-s2*s2,s4=2*c2*s2;
 double c5=c4*c-s4*s,s5=c4*s+s4*c;
 double c6=c4*c2-s4*s2,s6=c4*s2+s4*c2;
 double c7=c4*c3-s4*s3,s7=c4*s3+s4*c3;
 const double b1=1.056218433538229,b3=.12944173824159222,b5=-.07766504294495534,b7=-.15088834764831843;
 double f0=c4, d0=-64*s4;
 double f1=.75*(c2+s2)+.25*(c6-s6), d1=24*(c2-s2)-24*(c6+s6);
 double f2=.4375*c+.3125*c3+.1875*c5+.0625*c7+b1*s+b3*s3+b5*s5+b7*s7;
 double d2=16*(b1*c-.4375*s+3*(b3*c3-.3125*s3)+5*(b5*c5-.1875*s5)+7*(b7*c7-.0625*s7));
 double *z=bits+i*16;
 z[0]=1;z[1]=0;z[2]=f0;z[3]=d0;z[4]=f1;z[5]=d1;z[6]=f0*f1;z[7]=d0*f1+d1*f0;
 #pragma unroll
 for(int j=0;j<8;j+=2){z[8+j]=z[j]*f2;z[9+j]=z[j]*d2+z[j+1]*f2;}
}
extern "C" __global__ void syn95(const double *bits, const int *masks,double *p,double *d,int n,int r) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n*15*r)return;
 int c=i/r, j=i%r;
 int m=masks[j];
 double v[5],g[5];
 #pragma unroll
 for(int l=0;l<5;l++){
   int u=(c*5+l)*16+2*((m>>(6*l))&7);
   v[l]=bits[u];g[l]=bits[u+1];
 }
 double b=1;
 #pragma unroll
 for(int l=0;l<5;l++){g[l]*=b;b*=v[l];}
 p[i]=b;
 double q=1;
 #pragma unroll
 for(int l=4;l>=0;l--){d[i*5+l]=q*g[l];q*=v[l];}
}
extern "C" __global__ void link95(const double *p,const double *h,const double *v,double *loss,double *adj,int n,int r) {
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n*15*r)return;
 int a=i/(15*r), k=(i/r)%15;
 double lo=(k>0)?h[i]*p[i-r]:0.;
 double up=(a>0)?v[i]*p[i-15*r]:0.;
 double ri=(k<14)?h[i+r]*p[i+r]:0.;
 double dn=(a<n-1)?v[i+15*r]*p[i+15*r]:0.;
 loss[i]=(h[i]+v[i])-p[i]*(lo+up);
 adj[i]=-(lo+up+ri+dn);
}
extern "C" __global__ void pull95(const double *d,const double *adj,double *g,int n,int r) {
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n*75)return;
 int o=i/5*r;
 double val=0;
 for(int j=0;j<r;j++)val+=d[(o+j)*5+i%5]*adj[o+j];
 g[i]=val;
}
'''
class Native95(apex.Native):
    def __init__(self):
        orig=apex.CUDA_SRC
        apex.CUDA_SRC+=CUDA
        try: super().__init__()
        finally:apex.CUDA_SRC=orig
        for name in ('sig95','syn95','link95','pull95'):
            fn=ct.c_void_p()
            apex.assert_ok(self.drv.cuModuleGetFunction(ct.byref(fn),self.module,name.encode()))
            self.functions[name]=fn
device92.Native=Native95
class Parity(Bounded):
    def prepare(self,widths,checks,plant,fb=2):
        self.plant=plant
        self.rp=r=len(checks)
        self.widths=widths
        self.fb=fb
        # The same row basis must span every prefix of a graded code.
        self.C=rref(checks) if len(set(widths)-{0})==1 else checks
        self.masks=gpu([s for _,s in self.C],t.int32)
        self.hor=t.zeros((self.n,15,r),device="cuda",dtype=t.float64)
        self.ver=t.zeros_like(self.hor)
        self.anchor95=t.zeros_like(self.guide)
        self.cond95=t.zeros_like(self.guide)
        assert self.n==1397
    def parity(self,a):
        n,r=self.n,self.rp
        bits=t.empty((n*75,16),device='cuda',dtype=t.float64)
        p=t.empty_like(self.hor)
        d=t.empty((n*15*r,5),device='cuda',dtype=t.float64)
        adj,loss=t.empty_like(p),t.empty_like(p)
        g=t.empty_like(a)
        def run(tag,j,*args):
            self.native(tag,((j+255)//256,1),(256,1),*args)
        run('sig95',n*75,a,bits,n)
        run('syn95',n*15*r,bits,self.masks,p,d,n,r)
        run('link95',n*15*r,p,self.hor,self.ver,loss,adj,n,r)
        run('pull95',n*75,d,adj,g,n,r)
        return loss.sum(),g
    def validate(self,log):
        # Identical local equation on one complete bank, with a second
        # (exempt) bank prepended. Also test zero gradient on excluded rows.
        from v8_plsb_splitL_patch import parity_loss_splitL_plsb
        rng=np.random.default_rng(954)
        x=rng.uniform(-31,31,(48,75))
        x=np.rint(x)+.20*(x-np.rint(x))
        xx=np.zeros((self.n,75));xx[4:20]=x[-16:]
        H=np.array([[m>>j&1 for j in range(30)] for _,m in self.C],dtype='u1')
        for planted in (False,True):
            f,g=parity_loss_splitL_plsb(x,H,L_msb=15,L_lsb=15,free_banks=2,planted=planted,return_grad=True)
            assert not g[:32].any()
            self.hor.zero_();self.ver.zero_()
            self.hor[4:20,1:].fill_((.25 if planted else .5)/(16*14*self.rp))
            if planted:self.ver[5:20].fill_(.25/(15*15*self.rp))
            u,d=self.parity(gpu(xx*STEP));d=cpu(d)*STEP
            dif=abs(f-float(u));dg=abs(g[32:]-d[4:20]).max()
            assert dif<1e-11 and dg<1e-11 and not np.any(d[:4]) and not np.any(d[20:]),(dif,dg)
            log('fejer_check',plant=planted,absolute_merit_error=dif,maximum_gradient_error=dg,excluded_gradient_max=0.)
        self.hor.zero_();self.ver.zero_()
    def steer95(self,h,mask,threshold,j,theta,domains,rate_scale=1.):
        # Zero weight for absent banks, and for links incident only to frozen variables.
        # All rows here have address >= 76. The mixed bank is separated from its
        # missing 12 one-body rows. No gradient crosses a vertical bank boundary.
        self.set_guide(h,mask,threshold)
        self.steer(h,mask,j)
        r=self.rp
        h0=h.reshape(-1,15,5)
        cur=np.minimum(h0,max(threshold,1e-13)*6)
        weights=[]
        for _,m in self.C:
            lanes=[l for l in range(5) if (m>>(6*l))&7]
            weights.append(np.min(cur[:,:,lanes],axis=2))
        weights=np.stack(weights,axis=-1)
        links=np.arange(r)[None,:]<np.asarray(self.widths)[:,None]
        hs=np.zeros_like(weights);vs=np.zeros_like(weights)
        hs[:,1:]=np.minimum(weights[:,1:],weights[:,:-1])*links[None,1:]
        if self.plant:
            node=links.copy(); node[:-1]|=links[1:]
            vs[1:]=np.minimum(weights[1:],weights[:-1])*node[None]
            vs[(np.arange(len(vs))+76)%16==0]=0
        hs[np.arange(len(hs))+76<16*self.fb]=0
        vs[np.arange(len(vs))+76<16*self.fb]=0
        # Early Fejer curvature, then stronger as locks accumulate. The free-code
        # surrogate favors zero delta, while the actual solver admits all offsets.
        rate=rate_scale*STEP**2*(.0007+.005*(min(j,240)/240)**2+.02*(max(0,j-240)/80)**2)
        self.hor.copy_(gpu(rate*hs));self.ver.copy_(gpu(rate*vs))
        # Conditional nearest-lattice envelope, with centers held fixed during a wave.
        self.cond95.zero_()
        if domains is not None:
            center,rank=domains
            lam=.003+.090*np.clip((j-150)/160,0.,1.)**1.7
            t0=h/(h+max(threshold,1e-18)*.16)
            self.anchor95.copy_(gpu(center*STEP))
            self.cond95.copy_(gpu(lam*h*t0*(~mask)*(3-rank)/3.))
    def extra95(self,a):
        p,dp=self.parity(a)
        delta=a-self.anchor95
        return p+(self.cond95*delta.square()).sum(),dp+2*self.cond95*delta
    def full(self,x):
        f,e=super().full(x)
        p,_=self.extra95(self.split(x)[0])
        return f+float(p),e
    def fg(self):
        info,g,d=super().fg()
        p,dp=self.extra95(self.split(self.trial)[0])
        info[0].add_(p)
        self.split(g)[0].add_(dp*self.free)
        return info,g,d

