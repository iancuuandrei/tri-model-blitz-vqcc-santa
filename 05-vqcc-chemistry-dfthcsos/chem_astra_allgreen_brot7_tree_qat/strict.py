# SPDX-License-Identifier: Apache-2.0
"""Extra cone continuation at the true gap and positive fixed-word controls."""
from polish import *
from continuous import relax
from refine import tilted_offset,correct,metrics

class ConeFixed(Compressed):
    def value_grad(self,x):
        val,g,e=super().value_grad(x.square())
        return val,2*x*g,e
    def pre(self,x,eps):
        q=x.view(self.r,self.b,self.c)
        S=self.G.diagonal(dim1=0,dim2=1).permute(2,0,1)
        w=q*q
        gram=w.mT@S@w
        hw=4*w*gram.diagonal(dim1=1,dim2=2).unsqueeze(1)
        blocks=4*(q.unsqueeze(3)*q.unsqueeze(2))*gram[:,None]
        blocks.diagonal(dim1=-2,dim2=-1).add_(.045*hw+eps*hw.mean().clamp(min=1e-10))
        return (t.cholesky_inverse(t.linalg.cholesky_ex(blocks).L),)
    def h0(self,g,pre):
        return (pre[0]@g.view(self.r,self.b,self.c,1)).flatten()
def positive(tag):
    f=np.load('edit'+tag+'.npz')
    E=f['tree_edges'];Z=f['angle_words'];orig=f['w']
    M=gpu(np.load('reference.npz')['v'],F64)
    D=gpu(pack(np.load('density.npy')),F64);D/=D.norm()
    table=Table(M+.0021*t.outer(D,D),E,gpu(orig,F64),gpu(Z,F64))
    F=ConeFixed(table,0.)
    x=table.w.flatten().float().clamp(min=.00000005).sqrt()
    run=solver(F,x,hist=11,eps=.003)
    x=run(x,3600)
    table.w=x.view_as(table.w).square().double()
    y=table.residual()[2].flatten(0,1)
    val=float((y.T@y-M).norm())*1e3
    np.savez('pos'+tag+'.npz',angle_words=Z,w=cpu(table.w),bits=7,tree_edges=E,progress=1.)
    print('positive fixed',tag,val,flush=True)
def strict_continuous():
    Z=np.load('reference.npz');M=Z['v'];A=Z['a'];G=float(Z['g0'])
    den=pack(np.load('density.npy'))
    D=den/np.linalg.norm(den);target=M+.00232*np.outer(D,D)
    U,W=loadvw('long45')
    records=[]
    for k in range(1,5):
        U,W=relax(target,U,W,8000,'aug45_'+str(k),.0025)
        y=makeY(U,W)
        for mu in (.29,.39):
            o=tilted_offset(A,y,den,mu,90)
            R,O,H=correct(W,o,A,y,G)
            actual=makeY_gpu(U,R)
            row=metrics(H,G,R,O,np.linalg.eigh(H)[1].T,float((actual.T@actual-gpu(M,F64)).norm()))
            row.update(positive_price=mu,stage=k)
            records.append(row)
            print('corrected',row,flush=True)
            Path('strict-continuous.json').write_text(json.dumps(records,indent=2)+'\n')
            if row['lambda_eff']<=46.9 and row['error_2']<=.0145:
                np.savez('strict-continuous.npz',V=U,W=R,O=O)
                return
    print('continuation ended',flush=True)
if __name__=='__main__':
    t.manual_seed(6841);t.use_deterministic_algorithms(True)
    positive('45')
    positive('48')
    t.cuda.empty_cache()
    strict_continuous()
